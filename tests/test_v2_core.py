"""Unit tests for wind_surrogator v2 (Phases F0–F1, no OpenFOAM runtime required)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from windsurrogate import foamio
from windsurrogate.config import load_config
from windsurrogate.foamcase import POLY_FILES
from windsurrogate.v2 import load_v2_config
from windsurrogate.v2.analytical import (
    agnesi_linear_hydrostatic,
    bell_hill_3d,
    hunt_snyder_dividing_height,
    schar_fourier_solution,
    schar_terrain,
    wave_comparison_metrics,
    witch_of_agnesi,
)
from windsurrogate.v2.foamcase import write_v2_case
from windsurrogate.v2.mesh import (
    GROUND_ORDER,
    INLET_ORDER,
    OUTLET_ORDER,
    StratifiedGeometry,
    block_mesh_dict_v2,
    build_mesh_points,
    capped_z_nodes,
    cell_centres_from_points,
    patch_face_z,
    sigma_mesh_points,
    sleve_mesh_points,
)
from windsurrogate.v2.postprocess import (
    estimate_dividing_streamline,
    load_v2_fields,
    read_symm_tensor_field,
)
from windsurrogate.v2.profiles import constant_n_profile, tabulated_profile, two_layer_profile
from windsurrogate.v2.sponge import compute_sponge_tau, fv_options_dict


def _make_fake_topo(geom: StratifiedGeometry, topo_dir: Path) -> None:
    poly = topo_dir / "constant/polyMesh"
    poly.mkdir(parents=True, exist_ok=True)
    for name in POLY_FILES:
        (poly / name).write_text("dummy\n")
    np.save(topo_dir / GROUND_ORDER, np.arange(geom.nx * geom.ny, dtype=np.int64))
    np.save(topo_dir / INLET_ORDER, np.arange(geom.nz * geom.ny, dtype=np.int64))
    np.save(topo_dir / OUTLET_ORDER, np.arange(geom.nz * geom.ny, dtype=np.int64))


# --------------------------------------------------------------------------- config isolation
def test_v2_config_isolated_from_v1():
    c1 = load_config()
    c2 = load_v2_config(overrides=["geometry.is_2d=true", "solver.mode=transient"])
    assert "sponge" not in c1
    assert c1["geometry"]["dx"] == 50.0
    assert c2["geometry"]["is_2d"] is True
    assert c2["solver"]["mode"] == "transient"
    assert c2["flow"]["TRef"] == 300.0


# --------------------------------------------------------------------------- profiles & hydrostatic p_rgh
def test_constant_n_hydrostatic_and_froude():
    U0, N = 10.0, 0.01
    prof = constant_n_profile(U0=U0, N=N, T_ref=300.0, g=9.81, z0=None)
    z = np.linspace(0.0, 18000.0, 361)
    assert np.allclose(prof.brunt_vaisala(z[1:-1]), N, rtol=1e-6)
    assert math.isclose(prof.froude_number(500.0), U0 / (N * 500.0), rel_tol=1e-4)

    # Exact closed form for constant N: p_rgh_bg(z) = -0.5 * N^2 * z^2.
    p_rgh = prof.p_rgh_bg(z)
    p_exact = -0.5 * (N ** 2) * (z ** 2)
    assert np.allclose(p_rgh, p_exact, rtol=1e-6, atol=1e-6)

    # Check total kinematic pressure satisfies dp/dz = -rhok * g.
    p_tot = p_rgh - prof.rhok(z) * prof.g * z
    dp_dz = np.gradient(p_tot, z)
    assert np.allclose(dp_dz[2:-2], -prof.rhok(z[2:-2]) * prof.g, rtol=1e-4)


def test_two_layer_and_tabulated_hydrostatic_identity():
    prof2 = two_layer_profile(U0=15.0, N_lower=0.02, N_upper=0.008, z_inv=1800.0, delta_theta=4.0, z0=0.05)
    z = np.linspace(0.0, 12000.0, 601)
    p_rgh = prof2.p_rgh_bg(z)
    dp_rgh_dz = np.gradient(p_rgh, z)
    dth_dz = np.gradient(prof2.theta(z), z)
    expected = -prof2.g * prof2.beta * z * dth_dz
    assert np.allclose(dp_rgh_dz[3:-3], expected[3:-3], rtol=2e-3, atol=1e-2)
    # ABL wind approaches 0 at ground and U0 aloft.
    assert prof2.speed(0.0) < 1e-6
    assert 0.9 * 15.0 < prof2.speed(8000.0) <= 15.05

    # Tabulated profile (ERA5-style levels).
    zg = np.array([0.0, 500.0, 1500.0, 3000.0, 6000.0, 12000.0])
    ug = np.array([4.0, 8.0, 12.0, 15.0, 20.0, 25.0])
    tg = np.array([295.0, 297.0, 303.0, 308.0, 318.0, 342.0])
    ptab = tabulated_profile(zg, ug, tg)
    p_tab = ptab.p_rgh_bg(z)
    p_tot = p_tab - ptab.rhok(z) * ptab.g * z
    dp_dz = np.gradient(p_tot, z)
    assert np.allclose(dp_dz[5:-5], -ptab.rhok(z[5:-5]) * ptab.g, rtol=5e-3)


# --------------------------------------------------------------------------- mesh & SLEVE vs sigma
def test_capped_z_nodes_and_sleve_vs_sigma():
    z = capped_z_nodes(first=10.0, total=16000.0, nz=80, max_dz=260.0)
    assert len(z) == 81
    assert z[0] == 0.0 and math.isclose(z[-1], 16000.0)
    dz = np.diff(z)
    assert np.all(dz > 0)
    assert dz[0] == pytest.approx(10.0, rel=1e-2)
    assert dz.max() <= 261.0

    cfg = load_v2_config(
        overrides=[
            "geometry.is_2d=true",
            "geometry.dx=250",
            "geometry.fine_x_min=-15000",
            "geometry.fine_x_max=15000",
            "geometry.buf_upwind_m=5000",
            "geometry.buf_downwind_m=5000",
            "geometry.nz=60",
            "geometry.first_cell_m=50",
            "geometry.max_dz_m=350",
            "geometry.domain_top_m=16000",
        ]
    )
    geom = StratifiedGeometry.from_config(cfg)
    assert geom.ny == 1
    assert "type empty;" in block_mesh_dict_v2(geom.nx, geom.ny, geom.nz, is_2d=True)
    assert "type symmetry;" in block_mesh_dict_v2(geom.nx, 4, geom.nz, is_2d=False)

    h_1d = schar_terrain(geom.x_nodes, h0=250.0, a=5000.0, lam=4000.0)
    h_nodes = np.broadcast_to(h_1d[None, :], (geom.ny + 1, geom.nx + 1)).copy()
    pts_sig = sigma_mesh_points(geom, h_nodes)
    pts_slv = sleve_mesh_points(geom, h_nodes)

    for pts in (pts_sig, pts_slv):
        assert pts.shape == (geom.nz + 1, geom.ny + 1, geom.nx + 1, 3)
        assert np.allclose(pts[0, :, :, 2], h_nodes)
        assert np.allclose(pts[-1, :, :, 2], geom.domain_top_m)
        assert np.all(np.diff(pts[..., 2], axis=0) > 0.0)
        xc, yc, zc, agl = cell_centres_from_points(pts)
        assert xc.shape == (geom.nz, geom.ny, geom.nx)
        assert np.all(agl > 0.0)
        assert patch_face_z(pts, "inlet").shape == (geom.nz, geom.ny)

    # At mid-altitude (~6 km), SLEVE must damp terrain corrugations much faster than linear sigma.
    k_mid = int(np.argmin(np.abs(geom.z_flat_nodes() - 6000.0)))
    amp_sig = np.ptp(pts_sig[k_mid, 0, :, 2])
    amp_slv = np.ptp(pts_slv[k_mid, 0, :, 2])
    assert amp_slv < 0.4 * amp_sig


# --------------------------------------------------------------------------- sponge
def test_sponge_tau_and_fv_options():
    xc = np.broadcast_to(np.linspace(-10000, 20000, 31)[None, None, :], (20, 1, 31))
    zc = np.broadcast_to(np.linspace(0, 12000, 20)[:, None, None], (20, 1, 31))
    tau = compute_sponge_tau(xc, zc, z_start=7200.0, z_top=12000.0, tau_max=0.01,
                             x_out_start=15000.0, x_out_end=20000.0)
    phys = (zc <= 7200.0) & (xc <= 15000.0)
    assert np.all(tau[phys] == 0.0)
    assert tau[-1, 0, 0] == pytest.approx(0.01, rel=1e-6)
    assert tau[0, 0, -1] == pytest.approx(0.01, rel=1e-6)

    cfg = load_v2_config()
    txt_turb = fv_options_dict(cfg, beta=1 / 300.0, has_turbulence=True)
    assert "vectorCodedSource" in txt_turb
    assert "scalarCodedSource" in txt_turb
    assert "atmBuoyancyTurbSource" in txt_turb
    assert "rho             rhok;" in txt_turb
    txt_lam = fv_options_dict(cfg, beta=1 / 300.0, has_turbulence=False)
    assert "atmBuoyancyTurbSource" not in txt_lam


# --------------------------------------------------------------------------- analytical solutions
def test_agnesi_and_schar_analytical_properties():
    h0, a, U0, N = 100.0, 10000.0, 10.0, 0.01
    x = np.linspace(-100000.0, 100000.0, 4001)
    z0 = np.zeros_like(x)
    sol0 = agnesi_linear_hydrostatic(x, z0, h0=h0, a=a, U0=U0, N=N)
    h = witch_of_agnesi(x, h0=h0, a=a)
    dh_dx = np.gradient(h, x)
    assert np.allclose(sol0["eta"], h, rtol=1e-10)
    assert np.allclose(sol0["w"][10:-10], U0 * dh_dx[10:-10], rtol=1e-3, atol=1e-5)

    # Surface kinematic drag integral must equal pi/4 * N * U0 * h0^2.
    p_surf = -U0 * sol0["u_prime"]
    drag_num = float(np.trapezoid(p_surf * dh_dx, x))
    assert math.isclose(drag_num, sol0["drag_exact"], rel_tol=5e-3)

    # Phase repeats every lambda_z = 2*pi*U0/N.
    lz = float(sol0["lambda_z"])
    sol_lz = agnesi_linear_hydrostatic(x, np.full_like(x, lz), h0=h0, a=a, U0=U0, N=N)
    assert np.allclose(sol_lz["w"], sol0["w"], atol=1e-10)

    # Schar FFT: matches terrain at z=0 and decays evanescent small-scale ripples aloft.
    xs = np.linspace(-20000.0, 20000.0, 201)
    zs = np.array([0.0, 2000.0, 8000.0])
    XX, ZZ = np.meshgrid(xs, zs)
    ss = schar_fourier_solution(XX, ZZ)
    h_s = schar_terrain(xs)
    assert np.sqrt(np.mean((ss["eta"][0] - h_s) ** 2)) / h0 < 0.01
    # Propagating envelope still has clear w at z=8 km.
    assert np.max(np.abs(ss["w"][2])) > 0.05

    # Hunt & Snyder reference + wave_comparison_metrics identity.
    assert hunt_snyder_dividing_height(0.3) == pytest.approx(0.7)
    assert hunt_snyder_dividing_height(1.5) == 0.0
    m = wave_comparison_metrics(XX, ZZ, ss["w"], ss["w"], ss["theta_prime"], ss["theta_prime"],
                                (-15000, 15000), 9000, 7000)
    assert m["w_rel_rmse"] == 0.0 and m["w_corr"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- dry-run case writer & postprocess
@pytest.mark.parametrize(
    "is_2d,mode,turb,gbc",
    [
        (True, "steady", "laminar", "slip"),
        (False, "steady", "kEpsilon", "noSlip"),
        (True, "transient", "kOmegaSST", "noSlip"),
    ],
)
def test_write_v2_case_dry_run(tmp_path: Path, is_2d: bool, mode: str, turb: str, gbc: str):
    cfg = load_v2_config(
        overrides=[
            f"geometry.is_2d={str(is_2d).lower()}",
            "geometry.dx=1000",
            "geometry.fine_x_min=-2000",
            "geometry.fine_x_max=2000",
            "geometry.fine_y_min=-1000",
            "geometry.fine_y_max=1000",
            "geometry.buf_upwind_m=1000",
            "geometry.buf_downwind_m=1000",
            "geometry.buf_lateral_m=1000",
            "geometry.nz=10",
            "geometry.first_cell_m=50",
            "geometry.max_dz_m=1500",
            "geometry.domain_top_m=6000",
            f"solver.mode={mode}",
            f"flow.turbulence_model={turb}",
            f"flow.ground_bc={gbc}",
        ]
    )
    geom = StratifiedGeometry.from_config(cfg)
    topo = tmp_path / "topo"
    _make_fake_topo(geom, topo)
    case_dir = tmp_path / f"case_{mode}_{turb}"
    h_nodes = np.zeros((geom.ny + 1, geom.nx + 1))
    prof = constant_n_profile(U0=10.0, N=0.01, z0=None if gbc == "slip" else 0.1)

    meta = write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
    assert meta["n_cells"] == geom.n_cells
    for rel in (
        "0/U", "0/T", "0/p_rgh", "0/alphat", "0/tauSponge", "0/U_bg", "0/T_bg",
        "constant/g", "constant/transportProperties", "constant/turbulenceProperties",
        "constant/radiationProperties", "constant/fvOptions",
        "system/controlDict", "system/fvSchemes", "system/fvSolution", "system/decomposeParDict",
    ):
        assert (case_dir / rel).exists(), f"missing {rel}"

    # Verify fields round-trip cleanly through foamio.
    p_rgh = foamio.read_internal_field(case_dir / "0/p_rgh", geom.n_cells)
    assert np.all(np.isfinite(p_rgh)) and np.min(p_rgh) < 0.0
    if turb == "laminar":
        assert not (case_dir / "0/k").exists()
    else:
        assert (case_dir / "0/k").exists()
        assert (case_dir / ("0/omega" if turb == "kOmegaSST" else "0/epsilon")).exists()
    fv_sol = (case_dir / "system/fvSolution").read_text()
    assert '$"' not in fv_sol, "OpenFOAM cannot expand $ macros on quoted regex keys"
    if mode == "transient":
        assert "buoyantBoussinesqPimpleFoam" in (case_dir / "system/controlDict").read_text()
        assert "PIMPLE" in fv_sol
    else:
        assert "buoyantBoussinesqSimpleFoam" in (case_dir / "system/controlDict").read_text()


def test_postprocess_symm_tensor_and_dividing_streamline(tmp_path: Path):
    # Test symmTensor reader + load_v2_fields on a synthetic time dir.
    cfg = load_v2_config(
        overrides=[
            "geometry.is_2d=false",
            "geometry.dx=500",
            "geometry.fine_x_min=-3000",
            "geometry.fine_x_max=3000",
            "geometry.fine_y_min=-3000",
            "geometry.fine_y_max=3000",
            "geometry.buf_upwind_m=1000",
            "geometry.buf_downwind_m=1000",
            "geometry.buf_lateral_m=1000",
            "geometry.nz=20",
            "geometry.first_cell_m=40",
            "geometry.max_dz_m=500",
            "geometry.domain_top_m=4000",
            "geometry.vertical_coord=sigma",
        ]
    )
    geom = StratifiedGeometry.from_config(cfg)
    h0, a = 500.0, 1200.0
    X, Y = np.meshgrid(geom.x_nodes, geom.y_nodes)
    h_nodes = bell_hill_3d(X, Y, h0=h0, a=a)
    pts = build_mesh_points(geom, h_nodes)
    xc, yc, zc, agl = cell_centres_from_points(pts)

    # Synthetic 3D blocked flow: below z = 0.6*h0 deflect strongly around hill in +y;
    # above z = 0.6*h0 follow terrain slope over the summit (w = u * dh/dx).
    hc = 0.25 * (h_nodes[:-1, :-1] + h_nodes[:-1, 1:] + h_nodes[1:, :-1] + h_nodes[1:, 1:])
    dh_dx = np.gradient(hc, xc[0, 0, :], axis=1)
    U = np.zeros((*xc.shape, 3))
    U[..., 0] = 10.0
    blocked = (zc < 0.6 * h0) & (xc < 0.2 * a)
    U[..., 1] = np.where(blocked, 15.0, 0.0)
    U[..., 2] = np.where(~blocked, 10.0 * dh_dx[None, :, :], 0.0)
    fields = dict(xc=xc, yc=yc, zc=zc, agl=agl, U=U)
    div = estimate_dividing_streamline(fields, h_nodes, geom, h0=h0, a=a, n_levels=21)
    assert 0.45 <= div["z_div_over_h0"] <= 0.75

    # Verify read_symm_tensor_field on uniform and nonuniform ASCII files.
    st_file = tmp_path / "UPrime2Mean"
    n = 4
    vals = "\n".join(f"({i + 1} 0 0 {i + 2} 0 {i + 3})" for i in range(n))
    st_file.write_text(
        foamio.header("volSymmTensorField", "UPrime2Mean", "100")
        + f"dimensions [0 2 -2 0 0 0 0];\ninternalField nonuniform List<symmTensor>\n{n}\n(\n{vals}\n);\n"
    )
    arr = read_symm_tensor_field(st_file, n)
    assert arr.shape == (4, 6)
    assert np.allclose(arr[:, 0], [1, 2, 3, 4])
    assert np.allclose(arr[:, 5], [3, 4, 5, 6])
