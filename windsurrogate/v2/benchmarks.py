"""Phase F1 canonical benchmark suite for wind_surrogator v2 stratified solver.

Benchmarks:
  0. sponge_decay : Micro-test verifying Rayleigh sponge sign and decay rate (~10 s).
  1. flat         : Stratified flat ground (hydrostatic balance & horizontal homogeneity).
  2. agnesi       : 2D linear hydrostatic Witch of Agnesi vs closed-form solution (with & without sponge).
  3. schar        : 2D Schar et al. (2002) multi-scale wave (SLEVE vs linear sigma).
  4. hunt_snyder  : 3D bell hill blocking & dividing streamline across Fr = 0.3, 0.5, 1.0, 2.0 (MPI).
  5. durran_jump  : 2D two-layer / inversion hydraulic jump & downslope windstorm (SIMPLE vs PIMPLE).
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np

from .. import foamio
from ..foamcase import foam_env
from . import load_v2_config
from .analytical import (
    agnesi_linear_hydrostatic,
    bell_hill_3d,
    hunt_snyder_dividing_height,
    schar_fourier_solution,
    schar_terrain,
    wave_comparison_metrics,
    witch_of_agnesi,
)
from .foamcase import write_v2_case
from .mesh import StratifiedGeometry, build_mesh_points, cell_centres_from_points, make_topology_v2
from .postprocess import (
    centreline_slice,
    estimate_dividing_streamline,
    load_v2_fields,
    surface_wave_drag_2d,
)
from .profiles import constant_n_profile, two_layer_profile
from .runner import run_v2_case

ALL_BENCHMARKS = ("sponge_decay", "flat", "agnesi", "schar", "hunt_snyder", "durran_jump")


def _subcfg(base_cfg, updates: dict):
    cfg = copy.deepcopy(dict(base_cfg))
    for sec, vals in updates.items():
        if isinstance(vals, dict) and isinstance(cfg.get(sec), dict):
            cfg[sec].update(vals)
        else:
            cfg[sec] = vals
    return type(base_cfg)(cfg)


def _mesh_terrain_2d(geom: StratifiedGeometry, fn) -> np.ndarray:
    h_1d = fn(geom.x_nodes)
    # Taper terrain smoothly to 0 in outer 20% of horizontal buffers so inlet/outlet are strictly flat.
    x0, x1, _, _ = geom.domain_bounds
    w_lo = np.clip((geom.x_nodes - x0) / max(0.35 * geom.buf_upwind_m, 1.0), 0.0, 1.0)
    w_hi = np.clip((x1 - geom.x_nodes) / max(0.35 * geom.buf_downwind_m, 1.0), 0.0, 1.0)
    taper = 0.5 * (1.0 - np.cos(np.pi * w_lo)) * 0.5 * (1.0 - np.cos(np.pi * w_hi))
    h_1d = h_1d * taper
    return np.broadcast_to(h_1d[None, :], (geom.ny + 1, geom.nx + 1)).copy()


def _mesh_terrain_3d(geom: StratifiedGeometry, fn) -> np.ndarray:
    X, Y = np.meshgrid(geom.x_nodes, geom.y_nodes)
    h = fn(X, Y)
    x0, x1, y0, y1 = geom.domain_bounds
    wx = (
        0.5 * (1.0 - np.cos(np.pi * np.clip((X - x0) / max(0.35 * geom.buf_upwind_m, 1.0), 0.0, 1.0)))
        * 0.5 * (1.0 - np.cos(np.pi * np.clip((x1 - X) / max(0.35 * geom.buf_downwind_m, 1.0), 0.0, 1.0)))
    )
    wy = (
        0.5 * (1.0 - np.cos(np.pi * np.clip((Y - y0) / max(0.35 * geom.buf_lateral_m, 1.0), 0.0, 1.0)))
        * 0.5 * (1.0 - np.cos(np.pi * np.clip((y1 - Y) / max(0.35 * geom.buf_lateral_m, 1.0), 0.0, 1.0)))
    )
    return h * wx * wy


def _plot_wave_comparison(sl: dict, ref: dict, title: str, out_png: Path, z_max_km: float = 14.0) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_km = sl["x"] / 1000.0
    z_km = sl["z"] / 1000.0
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8), sharex=True, sharey=True)
    w_lim = max(float(np.percentile(np.abs(ref["w"]), 99.5)), 0.05)
    t_lim = max(float(np.percentile(np.abs(ref["theta_prime"]), 99.5)), 0.2)

    panels = [
        (axes[0, 0], sl["w"], -w_lim, w_lim, "CFD w (m/s)"),
        (axes[0, 1], ref["w"], -w_lim, w_lim, "Analytical w (m/s)"),
        (axes[1, 0], sl["theta_prime"], -t_lim, t_lim, "CFD theta' (K)"),
        (axes[1, 1], ref["theta_prime"], -t_lim, t_lim, "Analytical theta' (K)"),
    ]
    for ax, fld, vmin, vmax, lbl in panels:
        cf = ax.contourf(x_km, z_km, fld, levels=np.linspace(vmin, vmax, 21), cmap="RdBu_r", extend="both")
        ax.fill_between(x_km[0], 0.0, z_km[0], color="#3b4252", zorder=5)
        ax.set_title(lbl, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0.0, z_max_km)
        fig.colorbar(cf, ax=ax, shrink=0.88, pad=0.02)
    axes[1, 0].set_xlabel("x (km)")
    axes[1, 1].set_xlabel("x (km)")
    axes[0, 0].set_ylabel("z (km)")
    axes[1, 0].set_ylabel("z (km)")
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- 0. sponge_decay
def run_sponge_decay(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 1) -> dict:
    """Micro-test: perturb w'=+1 m/s and T'=+1 K inside the sponge and verify decay."""
    cfg = _subcfg(
        base_cfg,
        {
            "geometry": dict(
                is_2d=True, dx=500.0, fine_x_min=-10000.0, fine_x_max=10000.0,
                fine_y_min=-250.0, fine_y_max=250.0, buf_upwind_m=5000.0, buf_downwind_m=5000.0,
                buf_lateral_m=0.0, growth=1.15, max_cell_m=1000.0, nz=32, first_cell_m=150.0,
                max_dz_m=350.0, domain_top_m=10000.0, vertical_coord="sigma",
            ),
            "flow": dict(Uref=10.0, turbulence_model="laminar", ground_bc="slip", buoyancy_turb_source=False),
            "sponge": dict(enabled=True, top_start_frac=0.45, outlet_width_m=0.0, tau_max=0.02, damp_U=True, damp_T=True),
            "solver": dict(mode="transient", end_time_s=100.0, spinup_s=80.0, delta_t_s=5.0,
                           max_co=0.9, max_delta_t_s=10.0, write_interval_s=100.0, procs_per_case=1),
        },
    )
    geom = StratifiedGeometry.from_config(cfg)
    topo = work_dir / "_topo_sponge_decay"
    make_topology_v2(geom, topo, env)
    case_dir = work_dir / "sponge_decay"
    shutil.rmtree(case_dir, ignore_errors=True)
    h_nodes = np.zeros((geom.ny + 1, geom.nx + 1))
    prof = constant_n_profile(U0=10.0, N=0.01, z0=None)
    write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)

    # Inject a compact perturbation inside the upper sponge layer (z in [6.5, 9.0] km, |x| < 5 km).
    pts = build_mesh_points(geom, h_nodes, top=geom.domain_top_m)
    xc, _, zc, _ = cell_centres_from_points(pts)
    mask = (zc >= 6500.0) & (zc <= 9000.0) & (np.abs(xc) <= 5000.0)
    U0 = foamio.read_internal_field(case_dir / "0/U", geom.n_cells).reshape(geom.nz, geom.ny, geom.nx, 3)
    T0 = foamio.read_internal_field(case_dir / "0/T", geom.n_cells).reshape(geom.nz, geom.ny, geom.nx)
    U0[..., 2] += np.where(mask, 1.0, 0.0)
    T0 += np.where(mask, 1.0, 0.0)
    # Rewrite 0/U and 0/T keeping identical boundaryField blocks.
    for fname, arr, is_vec in [("0/U", U0, True), ("0/T", T0, False)]:
        p = case_dir / fname
        txt = p.read_text()
        bf_idx = txt.index("boundaryField")
        head = txt[: txt.index("internalField")]
        new_if = f"internalField   {foamio.nonuniform(arr.reshape(-1, 3) if is_vec else arr.reshape(-1))};\n\n"
        p.write_text(head + new_if + txt[bf_idx:])

    info = run_v2_case(cfg, case_dir, env)
    flds = load_v2_fields(geom, h_nodes, prof, case_dir, prefer_mean=False)
    w_rms_after = float(np.sqrt(np.mean(flds["U"][..., 2][mask] ** 2)))
    t_rms_after = float(np.sqrt(np.mean(flds["theta_prime"][mask] ** 2)))
    passed = (not info.get("diverged")) and w_rms_after < 0.45 and t_rms_after < 0.45
    return dict(
        benchmark="sponge_decay",
        passed=bool(passed),
        w_rms_after=round(w_rms_after, 4),
        theta_rms_after=round(t_rms_after, 4),
        wall_seconds=info.get("wall_seconds"),
        diverged=info.get("diverged"),
    )


# --------------------------------------------------------------------------- 1. flat
def run_flat(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 2) -> dict:
    """Flat stratified ground (Tier-1 laminar + Tier-2 ABL kEpsilon + atmBuoyancyTurbSource)."""
    results = {}
    for tier, turb, gbc, z0 in [
        ("tier1_laminar", "laminar", "slip", None),
        ("tier2_kEpsilon", "kEpsilon", "noSlip", 0.1),
    ]:
        cfg = _subcfg(
            base_cfg,
            {
                "geometry": dict(
                    is_2d=True, dx=250.0, fine_x_min=-10000.0, fine_x_max=10000.0,
                    fine_y_min=-125.0, fine_y_max=125.0, buf_upwind_m=5000.0, buf_downwind_m=5000.0,
                    buf_lateral_m=0.0, growth=1.15, max_cell_m=800.0, nz=56,
                    first_cell_m=50.0 if z0 is None else 8.0, max_dz_m=300.0,
                    domain_top_m=12000.0, vertical_coord="sigma",
                ),
                "flow": dict(Uref=10.0, turbulence_model=turb, ground_bc=gbc,
                             buoyancy_turb_source=(turb != "laminar"), z0=0.1),
                "sponge": dict(enabled=True, top_start_frac=0.65, tau_max=0.01),
                "solver": dict(mode="steady", max_iter=1200, min_iter=300, procs_per_case=min(procs, 4)),
            },
        )
        geom = StratifiedGeometry.from_config(cfg)
        topo = work_dir / f"_topo_flat_{tier}"
        make_topology_v2(geom, topo, env)
        case_dir = work_dir / f"flat_{tier}"
        shutil.rmtree(case_dir, ignore_errors=True)
        h_nodes = np.zeros((geom.ny + 1, geom.nx + 1))
        prof = constant_n_profile(U0=10.0, N=0.01, z0=z0, Lmax=float(cfg["flow"]["Lmax"]))
        write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
        info = run_v2_case(cfg, case_dir, env)
        flds = load_v2_fields(geom, h_nodes, prof, case_dir)
        sl = centreline_slice(flds)
        m = (sl["x"] >= -8000.0) & (sl["x"] <= 8000.0) & (sl["z"] <= 5000.0) & (sl["z"] >= 50.0)
        u_bg = prof.U_vec(sl["z"])[..., 0]
        rel_u_drift = float(np.max(np.abs(sl["u"][m] - u_bg[m]) / np.maximum(u_bg[m], 1.0)))
        max_w = float(np.max(np.abs(sl["w"][m])))
        max_th = float(np.max(np.abs(sl["theta_prime"][m])))
        results[tier] = dict(
            passed=bool(rel_u_drift < 0.03 and max_w < 0.05 and max_th < 0.1),
            max_rel_u_drift=round(rel_u_drift, 5),
            max_abs_w=round(max_w, 5),
            max_abs_theta_prime=round(max_th, 5),
            converged=info.get("converged"),
            wall_seconds=info.get("wall_seconds"),
        )
    return dict(
        benchmark="flat",
        passed=all(v["passed"] for v in results.values()),
        tiers=results,
    )


# --------------------------------------------------------------------------- 2. agnesi
def run_agnesi(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 4) -> dict:
    """2D linear hydrostatic Witch of Agnesi mountain wave (h0=100 m, a=10 km, U=10, N=0.01)."""
    h0, a, U0, N = 100.0, 10_000.0, 10.0, 0.01
    H = 18_000.0
    runs = {}
    for tag, sp_on in [("with_sponge", True), ("no_sponge", False)]:
        cfg = _subcfg(
            base_cfg,
            {
                "geometry": dict(
                    is_2d=True, dx=400.0, fine_x_min=-40000.0, fine_x_max=50000.0,
                    fine_y_min=-200.0, fine_y_max=200.0, buf_upwind_m=40000.0, buf_downwind_m=50000.0,
                    buf_lateral_m=0.0, growth=1.12, max_cell_m=2000.0, nz=90,
                    first_cell_m=80.0, max_dz_m=220.0, domain_top_m=H, vertical_coord="sleve",
                    sleve_s1_m=5000.0, sleve_s2_m=2000.0, sleve_filter_m=4000.0,
                ),
                "flow": dict(Uref=U0, turbulence_model="laminar", ground_bc="slip", buoyancy_turb_source=False),
                "sponge": dict(enabled=sp_on, top_start_frac=0.55, outlet_width_m=25000.0, tau_max=0.006),
                "solver": dict(mode="steady", max_iter=2500, min_iter=500, conv_tol=1e-3,
                               procs_per_case=min(procs, 4)),
            },
        )
        geom = StratifiedGeometry.from_config(cfg)
        topo = work_dir / "_topo_agnesi"
        make_topology_v2(geom, topo, env)
        case_dir = work_dir / f"agnesi_{tag}"
        shutil.rmtree(case_dir, ignore_errors=True)
        h_nodes = _mesh_terrain_2d(geom, lambda x: witch_of_agnesi(x, h0=h0, a=a))
        prof = constant_n_profile(U0=U0, N=N, z0=None)
        write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
        info = run_v2_case(cfg, case_dir, env)
        flds = load_v2_fields(geom, h_nodes, prof, case_dir)
        sl = centreline_slice(flds)
        ref = agnesi_linear_hydrostatic(sl["x"], sl["z"], h0=h0, a=a, U0=U0, N=N)
        met = wave_comparison_metrics(
            sl["x"], sl["z"], sl["w"], ref["w"], sl["theta_prime"], ref["theta_prime"],
            x_window=(-30000.0, 35000.0), z_phys_max=9500.0, z_sponge_min=13500.0,
        )
        drag_cfd = surface_wave_drag_2d(flds, h_nodes, geom, profile=prof)
        drag_ratio = drag_cfd / float(ref["drag_exact"])
        met.update(
            drag_cfd=round(drag_cfd, 3),
            drag_exact=round(float(ref["drag_exact"]), 3),
            drag_ratio=round(drag_ratio, 4),
            converged=info.get("converged"),
            wall_seconds=info.get("wall_seconds"),
        )
        runs[tag] = met
        if sp_on:
            _plot_wave_comparison(
                sl, ref,
                f"F1 Witch of Agnesi (h0=100 m, a=10 km, N=0.01): w rel-RMSE={met['w_rel_rmse']:.3f}, D/D_ex={drag_ratio:.2f}",
                out_dir / "agnesi_comparison.png", z_max_km=16.0,
            )

    ws = runs["with_sponge"]
    passed = (ws["w_rel_rmse"] < 0.20) and (ws["theta_rel_rmse"] < 0.20) and (0.80 <= ws["drag_ratio"] <= 1.20)
    return dict(benchmark="agnesi", passed=bool(passed), runs=runs)


# --------------------------------------------------------------------------- 3. schar
def run_schar(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 4) -> dict:
    """2D Schar et al. (2002) multi-scale wave: compare SLEVE vs linear sigma vertical mesh."""
    h0, a, lam, U0, N = 250.0, 5000.0, 4000.0, 10.0, 0.01
    H = 20_000.0
    runs = {}
    for vcoord in ("sleve", "sigma"):
        cfg = _subcfg(
            base_cfg,
            {
                "geometry": dict(
                    is_2d=True, dx=200.0, fine_x_min=-20000.0, fine_x_max=25000.0,
                    fine_y_min=-100.0, fine_y_max=100.0, buf_upwind_m=20000.0, buf_downwind_m=25000.0,
                    buf_lateral_m=0.0, growth=1.12, max_cell_m=1200.0, nz=96,
                    first_cell_m=50.0, max_dz_m=240.0, domain_top_m=H, vertical_coord=vcoord,
                    sleve_s1_m=5000.0, sleve_s2_m=1500.0, sleve_filter_m=3000.0,
                ),
                "flow": dict(Uref=U0, turbulence_model="laminar", ground_bc="slip", buoyancy_turb_source=False),
                "sponge": dict(enabled=True, top_start_frac=0.50, outlet_width_m=15000.0, tau_max=0.008),
                "solver": dict(mode="steady", max_iter=2500, min_iter=500, conv_tol=1e-3,
                               procs_per_case=min(procs, 4)),
            },
        )
        geom = StratifiedGeometry.from_config(cfg)
        topo = work_dir / "_topo_schar"
        make_topology_v2(geom, topo, env)
        case_dir = work_dir / f"schar_{vcoord}"
        shutil.rmtree(case_dir, ignore_errors=True)
        h_nodes = _mesh_terrain_2d(geom, lambda x: schar_terrain(x, h0=h0, a=a, lam=lam))
        prof = constant_n_profile(U0=U0, N=N, z0=None)
        write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
        info = run_v2_case(cfg, case_dir, env)
        flds = load_v2_fields(geom, h_nodes, prof, case_dir)
        sl = centreline_slice(flds)
        ref = schar_fourier_solution(sl["x"], sl["z"], h0=h0, a=a, lam=lam, U0=U0, N=N)
        met = wave_comparison_metrics(
            sl["x"], sl["z"], sl["w"], ref["w"], sl["theta_prime"], ref["theta_prime"],
            x_window=(-15000.0, 20000.0), z_phys_max=9500.0, z_sponge_min=14000.0,
        )
        met.update(converged=info.get("converged"), wall_seconds=info.get("wall_seconds"))
        runs[vcoord] = met
        _plot_wave_comparison(
            sl, ref,
            f"F1 Schar et al. (2002) [{vcoord}]: w rel-RMSE={met['w_rel_rmse']:.3f}, r={met['w_corr']:.3f}",
            out_dir / f"schar_{vcoord}.png", z_max_km=16.0,
        )

    passed = runs["sleve"]["w_corr"] > 0.85 and runs["sleve"]["theta_corr"] > 0.85
    return dict(benchmark="schar", passed=bool(passed), runs=runs)


# --------------------------------------------------------------------------- 4. hunt_snyder
def run_hunt_snyder(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 8) -> dict:
    """3D Hunt & Snyder (1980) dividing streamline & blocking across Fr = 0.3, 0.5, 1.0, 2.0."""
    h0, a, U0 = 500.0, 1500.0, 10.0
    H = 10_000.0
    runs = {}
    for fr_target in (0.3, 0.5, 1.0, 2.0):
        N = U0 / (fr_target * h0)
        cfg = _subcfg(
            base_cfg,
            {
                "geometry": dict(
                    is_2d=False, dx=125.0, fine_x_min=-4000.0, fine_x_max=6000.0,
                    fine_y_min=-4000.0, fine_y_max=4000.0, buf_upwind_m=4000.0, buf_downwind_m=6000.0,
                    buf_lateral_m=4000.0, growth=1.18, max_cell_m=600.0, nz=56,
                    first_cell_m=20.0, max_dz_m=260.0, domain_top_m=H, vertical_coord="sleve",
                    sleve_s1_m=3000.0, sleve_s2_m=1000.0, sleve_filter_m=1500.0,
                ),
                "flow": dict(Uref=U0, turbulence_model="kEpsilon", ground_bc="noSlip",
                             buoyancy_turb_source=True, z0=0.05),
                "sponge": dict(enabled=True, top_start_frac=0.55, outlet_width_m=3000.0, tau_max=0.015),
                "solver": dict(mode="steady", max_iter=1500, min_iter=400, conv_tol=3e-3,
                               procs_per_case=max(1, procs)),
            },
        )
        geom = StratifiedGeometry.from_config(cfg)
        topo = work_dir / "_topo_hunt_snyder"
        make_topology_v2(geom, topo, env)
        tag = f"Fr_{fr_target:.1f}"
        case_dir = work_dir / f"hunt_snyder_{tag}"
        shutil.rmtree(case_dir, ignore_errors=True)
        h_nodes = _mesh_terrain_3d(geom, lambda x, y: bell_hill_3d(x, y, h0=h0, a=a))
        prof = constant_n_profile(U0=U0, N=N, z0=0.05, z_bl=500.0, Lmax=float(cfg["flow"]["Lmax"]))
        write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
        info = run_v2_case(cfg, case_dir, env)
        flds = load_v2_fields(geom, h_nodes, prof, case_dir)
        div = estimate_dividing_streamline(flds, h_nodes, geom, h0=h0, a=a)
        expected = hunt_snyder_dividing_height(fr_target)
        err = abs(div["z_div_over_h0"] - expected)
        runs[tag] = dict(
            Fr=fr_target,
            N=round(N, 5),
            z_div_over_h0_cfd=div["z_div_over_h0"],
            z_div_over_h0_theory=round(expected, 3),
            abs_error=round(err, 3),
            converged=info.get("converged"),
            wall_seconds=info.get("wall_seconds"),
            procs=procs,
        )

    # Plot dividing streamline height vs Fr.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frs = [r["Fr"] for r in runs.values()]
    cfd_z = [r["z_div_over_h0_cfd"] for r in runs.values()]
    fr_line = np.linspace(0.0, 2.2, 100)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(fr_line, np.maximum(0.0, 1.0 - fr_line), "--", color="#1b4965", lw=2, label="Hunt & Snyder (1 - Fr)")
    ax.scatter(frs, cfd_z, s=90, color="#009e73", zorder=5, label="v2 Boussinesq CFD (3D)")
    ax.set_xlabel("Froude number Fr = U / (N h)")
    ax.set_ylabel("Dividing streamline z_div / h")
    ax.set_title("F1 3D Blocking Benchmark (Hunt & Snyder 1980)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "hunt_snyder_blocking.png", dpi=150)
    plt.close(fig)

    passed = all(r["abs_error"] <= 0.20 for r in runs.values())
    return dict(benchmark="hunt_snyder", passed=bool(passed), runs=runs)


# --------------------------------------------------------------------------- 5. durran_jump
def run_durran_jump(base_cfg, work_dir: Path, out_dir: Path, env: dict, procs: int = 4) -> dict:
    """2D hydraulic jump / downslope windstorm (Durran 1986 two-layer profile).

    Compares steady buoyantBoussinesqSimpleFoam vs transient buoyantBoussinesqPimpleFoam
    and kEpsilon+atmBuoyancyTurbSource vs kOmegaSST.
    """
    h0, a, U0 = 600.0, 5000.0, 15.0
    H = 16_000.0
    runs = {}
    combos = [
        ("steady_kEpsilon", "steady", "kEpsilon"),
        ("transient_kEpsilon", "transient", "kEpsilon"),
        ("transient_kOmegaSST", "transient", "kOmegaSST"),
    ]
    for tag, mode, turb in combos:
        cfg = _subcfg(
            base_cfg,
            {
                "geometry": dict(
                    is_2d=True, dx=200.0, fine_x_min=-15000.0, fine_x_max=30000.0,
                    fine_y_min=-100.0, fine_y_max=100.0, buf_upwind_m=15000.0, buf_downwind_m=20000.0,
                    buf_lateral_m=0.0, growth=1.14, max_cell_m=1000.0, nz=80,
                    first_cell_m=10.0, max_dz_m=260.0, domain_top_m=H, vertical_coord="sleve",
                    sleve_s1_m=4500.0, sleve_s2_m=1200.0, sleve_filter_m=2500.0,
                ),
                "flow": dict(Uref=U0, turbulence_model=turb, ground_bc="noSlip",
                             buoyancy_turb_source=True, z0=0.05),
                "sponge": dict(enabled=True, top_start_frac=0.55, outlet_width_m=12000.0, tau_max=0.01),
                "solver": dict(
                    mode=mode,
                    max_iter=2000,
                    min_iter=500,
                    end_time_s=3600.0,
                    spinup_s=1800.0,
                    delta_t_s=2.0,
                    max_co=0.9,
                    max_delta_t_s=10.0,
                    write_interval_s=900.0,
                    procs_per_case=min(procs, 4),
                ),
            },
        )
        geom = StratifiedGeometry.from_config(cfg)
        topo = work_dir / "_topo_durran"
        make_topology_v2(geom, topo, env)
        case_dir = work_dir / f"durran_{tag}"
        shutil.rmtree(case_dir, ignore_errors=True)
        h_nodes = _mesh_terrain_2d(geom, lambda x: witch_of_agnesi(x, h0=h0, a=a))
        # Strong lower-layer stability (N_lower = 0.02 -> Fr ~ 1.25) + 4 K inversion at 1.8 km, weak N_upper = 0.008.
        prof = two_layer_profile(
            U0=U0, N_lower=0.02, N_upper=0.008, z_inv=1800.0, delta_theta=4.0,
            inv_thickness=250.0, z0=0.05, z_bl=600.0, Lmax=float(cfg["flow"]["Lmax"]),
        )
        write_v2_case(cfg, geom, h_nodes, prof, case_dir, topo)
        info = run_v2_case(cfg, case_dir, env)
        flds = load_v2_fields(geom, h_nodes, prof, case_dir, prefer_mean=(mode == "transient"))
        sl = centreline_slice(flds)
        lee = (sl["x"] > 0.0) & (sl["x"] < 20000.0) & (sl["agl"] < 1500.0)
        u_max_lee = float(np.max(sl["u"][lee]))
        u_min_lee = float(np.min(sl["u"][lee]))
        th_max_lee = float(np.max(sl["theta_prime"][lee]))
        runs[tag] = dict(
            mode=mode,
            turbulence_model=turb,
            Fr_bulk=round(prof.froude_number(h0, z_max=2000.0), 3),
            u_max_over_U0=round(u_max_lee / U0, 3),
            u_min_lee_ms=round(u_min_lee, 3),
            has_rotor_reversal=bool(u_min_lee < 0.0),
            max_foehn_warming_K=round(th_max_lee, 2),
            max_u_std_ms=round(float(np.max(sl["u_std"][lee])), 3) if "u_std" in sl else None,
            converged=info.get("converged"),
            wall_seconds=info.get("wall_seconds"),
        )
        if tag == "transient_kEpsilon":
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.8), sharex=True)
            x_km, z_km = sl["x"] / 1000.0, sl["z"] / 1000.0
            c1 = ax1.contourf(x_km, z_km, sl["u"] / U0, levels=np.linspace(-0.5, 2.5, 25), cmap="RdBu_r", extend="both")
            ax1.fill_between(x_km[0], 0.0, z_km[0], color="#3b4252", zorder=5)
            ax1.set_ylim(0.0, 10.0)
            ax1.set_xlim(-12.0, 25.0)
            ax1.set_ylabel("z (km)")
            ax1.set_title(f"F1 Durran Jump (transient kEpsilon): u/U0 (max={u_max_lee / U0:.2f})")
            fig.colorbar(c1, ax=ax1, label="u / U0")

            c2 = ax2.contourf(x_km, z_km, sl["theta_prime"], levels=np.linspace(-6, 10, 25), cmap="coolwarm", extend="both")
            ax2.fill_between(x_km[0], 0.0, z_km[0], color="#3b4252", zorder=5)
            ax2.set_ylim(0.0, 10.0)
            ax2.set_xlabel("x (km)")
            ax2.set_ylabel("z (km)")
            ax2.set_title(f"Potential temperature anomaly theta' (max lee warming = +{th_max_lee:.1f} K)")
            fig.colorbar(c2, ax=ax2, label="theta' (K)")
            fig.tight_layout()
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_dir / "durran_jump_transient.png", dpi=150)
            plt.close(fig)

    tk = runs["transient_kEpsilon"]
    passed = (tk["u_max_over_U0"] > 1.6) and (tk["max_foehn_warming_K"] > 1.5)
    return dict(benchmark="durran_jump", passed=bool(passed), runs=runs)


def run_benchmark_suite(
    suite: list[str] | tuple[str, ...] = ALL_BENCHMARKS,
    out_dir: Path | str = "benchmarks_f1",
    config_paths=None,
    overrides: list[str] | None = None,
    procs: int = 4,
    work_dir: Path | str | None = None,
) -> dict:
    """Run selected Phase F1 benchmarks and write summary.json + diagnostic PNGs."""
    cfg = load_v2_config(config_paths, overrides)
    env = foam_env(cfg["solver"]["activate"])
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir or cfg["output"]["work_dir"]).expanduser().resolve() / "_f1_bench"
    work.mkdir(parents=True, exist_ok=True)

    dispatch = {
        "sponge_decay": run_sponge_decay,
        "flat": run_flat,
        "agnesi": run_agnesi,
        "schar": run_schar,
        "hunt_snyder": run_hunt_snyder,
        "durran_jump": run_durran_jump,
    }
    summary = {"suite": list(suite), "results": {}}
    for name in suite:
        if name not in dispatch:
            raise ValueError(f"unknown F1 benchmark '{name}'; choose from {ALL_BENCHMARKS}")
        print(f"=== [v2 F1] running benchmark: {name} ===", flush=True)
        res = dispatch[name](cfg, work, out, env, procs=procs)
        summary["results"][name] = res
        print(json.dumps(res, indent=2), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    summary["all_passed"] = all(r.get("passed", False) for r in summary["results"].values())
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
