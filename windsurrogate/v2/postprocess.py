"""Post-processing for v2 stratified OpenFOAM cases (steady & transient)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .. import foamio
from ..postprocess import sample_agl
from .mesh import StratifiedGeometry, build_mesh_points, cell_centres_from_points
from .profiles import AtmosphericProfile


def read_symm_tensor_field(path: Path, n_cells: int) -> np.ndarray:
    """Read an ASCII OpenFOAM volSymmTensorField (6 components: xx xy xz yy yz zz)."""
    raw = Path(path).read_bytes()
    m = re.search(rb"internalField\s+(uniform|nonuniform)", raw)
    if m is None:
        raise ValueError(f"no internalField in {path}")
    pos = m.end()
    if m.group(1) == b"uniform":
        end = raw.index(b";", pos)
        txt = raw[pos:end].replace(b"(", b" ").replace(b")", b" ")
        val = np.array(txt.split(), dtype=np.float64)
        return np.tile(val, (n_cells, 1))
    m2 = re.compile(rb"List<symmTensor>\s*(\d+)\s*\(").search(raw, pos)
    if m2 is None:
        raise ValueError(f"expected List<symmTensor> in {path}")
    count = int(m2.group(1))
    end = raw.index(b"\n)", m2.end())
    body = raw[m2.end():end].replace(b"(", b" ").replace(b")", b" ")
    arr = np.array(body.split(), dtype=np.float64).reshape(count, 6)
    if count != n_cells:
        raise ValueError(f"{path}: {count} values, expected {n_cells}")
    return arr


def load_v2_fields(
    geom: StratifiedGeometry,
    h_nodes: np.ndarray,
    profile: AtmosphericProfile,
    case_dir: Path,
    top: float | None = None,
    prefer_mean: bool = False,
) -> dict:
    """Load 3D/2D fields from the latest time directory and compute perturbations."""
    tdir = foamio.latest_time_dir(case_dir)
    if tdir is None:
        raise RuntimeError(f"no result time directory in {case_dir}")
    nx, ny, nz = geom.nx, geom.ny, geom.nz
    n = geom.n_cells
    H = float(geom.domain_top_m if top is None else top)
    pts = build_mesh_points(geom, h_nodes, top=H)
    xc, yc, zc, agl = cell_centres_from_points(pts)

    use_mean = prefer_mean and (tdir / "UMean").exists() and (tdir / "TMean").exists()
    u_file = tdir / ("UMean" if use_mean else "U")
    t_file = tdir / ("TMean" if use_mean else "T")
    U = foamio.read_internal_field(u_file, n).reshape(nz, ny, nx, 3)
    T = foamio.read_internal_field(t_file, n).reshape(nz, ny, nx)
    p_rgh = foamio.read_internal_field(tdir / "p_rgh", n).reshape(nz, ny, nx)

    U_bg = profile.U_vec(zc)
    T_bg = profile.theta(zc)
    p_rgh_bg = profile.p_rgh_bg(zc)

    out = dict(
        time=float(tdir.name),
        used_mean=bool(use_mean),
        xc=xc,
        yc=yc,
        zc=zc,
        agl=agl,
        U=U,
        U_prime=U - U_bg,
        T=T,
        theta_prime=T - T_bg,
        p_rgh=p_rgh,
        p_rgh_prime=p_rgh - p_rgh_bg,
    )
    k_name = "kMean" if (use_mean and (tdir / "kMean").exists()) else "k"
    if (tdir / k_name).exists():
        out["k"] = foamio.read_internal_field(tdir / k_name, n).reshape(nz, ny, nx)
    if (tdir / "UPrime2Mean").exists():
        up2 = read_symm_tensor_field(tdir / "UPrime2Mean", n).reshape(nz, ny, nx, 6)
        # Diagonal variances: (uu, vv, ww) are indices (0, 3, 5).
        out["U_std"] = np.sqrt(np.maximum(up2[..., [0, 3, 5]], 0.0))
    if (tdir / "TPrime2Mean").exists():
        tp2 = foamio.read_internal_field(tdir / "TPrime2Mean", n).reshape(nz, ny, nx)
        out["T_std"] = np.sqrt(np.maximum(tp2, 0.0))
    return out


def centreline_slice(fields: dict) -> dict:
    """Extract the 2D vertical x-z cross-section at the domain centreline j = ny // 2."""
    j = fields["xc"].shape[1] // 2
    out = {
        "x": fields["xc"][:, j, :],
        "z": fields["zc"][:, j, :],
        "agl": fields["agl"][:, j, :],
        "u": fields["U"][:, j, :, 0],
        "v": fields["U"][:, j, :, 1],
        "w": fields["U"][:, j, :, 2],
        "u_prime": fields["U_prime"][:, j, :, 0],
        "theta_prime": fields["theta_prime"][:, j, :],
        "p_rgh_prime": fields["p_rgh_prime"][:, j, :],
    }
    if "k" in fields:
        out["k"] = fields["k"][:, j, :]
    if "U_std" in fields:
        out["u_std"] = fields["U_std"][:, j, :, 0]
        out["w_std"] = fields["U_std"][:, j, :, 2]
    return out


def sample_v2_agl(fields: dict, heights) -> dict:
    """Interpolate (U, theta_prime[, k]) to fixed AGL heights over the full grid."""
    h = np.asarray(heights, dtype=np.float64)
    out = {
        "heights": h,
        "U": sample_agl(fields["U"], fields["agl"], h),
        "theta_prime": sample_agl(fields["theta_prime"], fields["agl"], h),
    }
    if "k" in fields:
        out["k"] = sample_agl(fields["k"], fields["agl"], h)
    return out


def surface_wave_drag_2d(
    fields: dict,
    h_nodes: np.ndarray,
    geom: StratifiedGeometry,
    profile: AtmosphericProfile | None = None,
) -> float:
    """Kinematic 2D mountain wave drag D = integral p'_surf * (dh/dx) dx [m^3/s^2].

    Converts modified pressure perturbation to physical kinematic pressure perturbation:
        p' = p'_rgh + g * beta * theta' * z
    at the lowest cell layer and integrates against dh/dx.
    """
    j = fields["xc"].shape[1] // 2
    x_c = fields["xc"][0, j, :]
    z_c = fields["zc"][0, j, :]
    p_surf = fields["p_rgh_prime"][0, j, :].copy()
    if profile is not None:
        p_surf = p_surf + profile.g * profile.beta * fields["theta_prime"][0, j, :] * z_c
    h_c = 0.25 * (
        h_nodes[j, :-1] + h_nodes[j, 1:] + h_nodes[j + 1, :-1] + h_nodes[j + 1, 1:]
    )
    dh_dx = np.gradient(h_c, x_c)
    return float(np.trapezoid(p_surf * dh_dx, x_c))


def estimate_dividing_streamline(
    fields: dict,
    h_nodes: np.ndarray,
    geom: StratifiedGeometry,
    h0: float,
    a: float,
    n_levels: int = 25,
) -> dict:
    """Trace 3D streamlines released upwind at y=0 to find dividing streamline height z_div.

    Streamlines starting at x0 = -2.5*a, y0 = 0.05*a (tiny offset breaks exact symmetry)
    across z0 in [0.05*h0, 1.35*h0] are integrated with RK2 on the structured (x, y, z) grid.
    A streamline "passes over" if it reaches x >= 0 while staying within |y| < 0.65*a.
    """
    xc = fields["xc"][0, 0, :]
    yc = fields["yc"][0, :, 0]
    # Approximate interpolation in terrain-following (s_k, y, x) coordinates using zc profile at (j,i).
    U = fields["U"]
    zc = fields["zc"]
    nz, ny, nx = zc.shape

    def interp_u(xp: float, yp: float, zp: float) -> np.ndarray | None:
        if xp < xc[0] or xp > xc[-1] or yp < yc[0] or yp > yc[-1]:
            return None
        i = int(np.clip(np.searchsorted(xc, xp) - 1, 0, nx - 2))
        j = int(np.clip(np.searchsorted(yc, yp) - 1, 0, ny - 2))
        tx = (xp - xc[i]) / max(xc[i + 1] - xc[i], 1e-9)
        ty = (yp - yc[j]) / max(yc[j + 1] - yc[j], 1e-9)
        # Bilinear column z profile & velocity profile.
        w00, w10, w01, w11 = (1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty
        z_col = (
            w00 * zc[:, j, i] + w10 * zc[:, j, i + 1]
            + w01 * zc[:, j + 1, i] + w11 * zc[:, j + 1, i + 1]
        )
        if zp > z_col[-1]:
            return None
        if zp <= z_col[0]:
            # Ground-hugging streamline inside bottom half-cell: use lowest cell velocity.
            return (
                w00 * U[0, j, i] + w10 * U[0, j, i + 1]
                + w01 * U[0, j + 1, i] + w11 * U[0, j + 1, i + 1]
            )
        k = int(np.clip(np.searchsorted(z_col, zp) - 1, 0, nz - 2))
        tz = (zp - z_col[k]) / max(z_col[k + 1] - z_col[k], 1e-9)
        u_lo = (
            w00 * U[k, j, i] + w10 * U[k, j, i + 1]
            + w01 * U[k, j + 1, i] + w11 * U[k, j + 1, i + 1]
        )
        u_hi = (
            w00 * U[k + 1, j, i] + w10 * U[k + 1, j, i + 1]
            + w01 * U[k + 1, j + 1, i] + w11 * U[k + 1, j + 1, i + 1]
        )
        return (1.0 - tz) * u_lo + tz * u_hi

    z0_grid = np.linspace(0.05 * h0, 1.35 * h0, n_levels)
    x_start = max(-2.5 * a, float(xc[2]))
    y_start = min(0.05 * a, 0.5 * geom.dx)
    dt = max(geom.dx / max(float(np.abs(U[..., 0]).mean()), 1.0) * 0.4, 2.0)
    max_steps = int(12.0 * a / max(geom.dx, 1.0)) + 200

    passed_over = []
    trajectories = []
    for z0 in z0_grid:
        pos = np.array([x_start, y_start, z0], dtype=np.float64)
        traj = [pos.copy()]
        over = False
        for _ in range(max_steps):
            v1 = interp_u(pos[0], pos[1], pos[2])
            if v1 is None or np.linalg.norm(v1) < 1e-3:
                break
            mid = pos + 0.5 * dt * v1
            v2 = interp_u(mid[0], mid[1], mid[2])
            if v2 is None:
                break
            pos = pos + dt * v2
            traj.append(pos.copy())
            if pos[0] >= 0.25 * a:
                # Over the crest if it stayed near the centreline and rose near/above crest.
                over = abs(pos[1]) < 0.65 * a
                break
            if abs(pos[1]) >= 1.2 * a:
                over = False
                break
        passed_over.append(over)
        trajectories.append(np.asarray(traj))

    over_arr = np.asarray(passed_over, dtype=bool)
    if np.any(over_arr):
        z_div = float(z0_grid[int(np.argmax(over_arr))])
    else:
        z_div = float(h0)
    return dict(
        z_div_m=z_div,
        z_div_over_h0=round(z_div / h0, 3),
        z0_grid=z0_grid.tolist(),
        passed_over=over_arr.tolist(),
        trajectories=trajectories,
    )
