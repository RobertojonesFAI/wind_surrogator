"""2D/3D structured hexahedral meshes with SLEVE (Schar et al. 2002) and sigma coordinates.

Reuses v1's shared-topology pattern (one blockMesh per (nx, ny, nz, is_2d) shape,
moving only `points` per case) and records face-ordering arrays for ground, inlet,
and outlet patches so arbitrary vertical profiles U(z), T(z), p_rgh(z) can be written
as nonuniform boundary lists without compiling custom boundary conditions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage

from .. import foamio
from ..foamcase import control_dict, run
from ..geometry import _stretched_sizes, vertical_ratio

GROUND_ORDER = "ground_order.npy"
INLET_ORDER = "inlet_order.npy"
OUTLET_ORDER = "outlet_order.npy"


def capped_z_nodes(first: float, total: float, nz: int, max_dz: float | None = None) -> np.ndarray:
    """Return nz+1 vertical levels on [0, total] with dz[0] = first and dz <= max_dz.

    When max_dz is None (or cannot be reached), reduces to pure geometric stretching.
    """
    if first <= 0 or total <= 0 or nz < 1:
        raise ValueError(f"invalid vertical grid parameters: first={first}, total={total}, nz={nz}")
    if max_dz is None or first * nz >= total - 1e-9 or max_dz * nz <= total + 1e-9:
        r = vertical_ratio(first, total, nz)
        sizes = first * r ** np.arange(nz)
    else:
        # Solve sum_{k=0}^{nz-1} min(first * r^k, max_dz) == total by bisection.
        lo, hi = 1.0, 2.0
        k = np.arange(nz, dtype=np.float64)
        while np.minimum(first * hi ** k, max_dz).sum() < total:
            hi *= 1.5
            if hi > 1e6:
                break
        for _ in range(120):
            mid = 0.5 * (lo + hi)
            if np.minimum(first * mid ** k, max_dz).sum() < total:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        sizes = np.minimum(first * r ** k, max_dz)
        sizes *= total / sizes.sum()
    z = np.concatenate([[0.0], np.cumsum(sizes)])
    z[-1] = total
    return z


@dataclass(frozen=True)
class StratifiedGeometry:
    """Structured 2D or 3D box geometry in the wind-aligned frame (+x downwind)."""

    dx: float
    fine_x_min: float
    fine_x_max: float
    fine_y_min: float
    fine_y_max: float
    buf_upwind_m: float
    buf_downwind_m: float
    buf_lateral_m: float
    growth: float
    max_cell_m: float
    nz: int
    first_cell_m: float
    domain_top_m: float
    max_dz_m: float | None = 300.0
    is_2d: bool = False
    vertical_coord: str = "sleve"
    sleve_s1_m: float = 4500.0
    sleve_s2_m: float = 1500.0
    sleve_filter_m: float = 2500.0

    @classmethod
    def from_config(cls, cfg) -> "StratifiedGeometry":
        g = cfg["geometry"]
        return cls(**{k: g[k] for k in cls.__dataclass_fields__ if k in g})

    @property
    def domain_bounds(self) -> tuple[float, float, float, float]:
        x0 = self.fine_x_min - self.buf_upwind_m
        x1 = self.fine_x_max + self.buf_downwind_m
        if self.is_2d:
            return (x0, x1, -0.5 * self.dx, 0.5 * self.dx)
        y0 = self.fine_y_min - self.buf_lateral_m
        y1 = self.fine_y_max + self.buf_lateral_m
        return (x0, x1, y0, y1)

    def _axis_nodes(self, lo: float, hi: float, flo: float, fhi: float) -> np.ndarray:
        nfine = max(1, int(round((fhi - flo) / self.dx)))
        fine = np.linspace(flo, fhi, nfine + 1)
        left = _stretched_sizes(flo - lo, self.dx, self.growth, self.max_cell_m)
        right = _stretched_sizes(hi - fhi, self.dx, self.growth, self.max_cell_m)
        left_nodes = flo - np.cumsum(left)[::-1]
        right_nodes = fhi + np.cumsum(right)
        nodes = np.concatenate([left_nodes, fine, right_nodes])
        nodes[0], nodes[-1] = lo, hi
        return nodes

    @cached_property
    def x_nodes(self) -> np.ndarray:
        x0, x1, _, _ = self.domain_bounds
        return self._axis_nodes(x0, x1, self.fine_x_min, self.fine_x_max)

    @cached_property
    def y_nodes(self) -> np.ndarray:
        if self.is_2d:
            return np.array([-0.5 * self.dx, 0.5 * self.dx], dtype=np.float64)
        _, _, y0, y1 = self.domain_bounds
        return self._axis_nodes(y0, y1, self.fine_y_min, self.fine_y_max)

    @property
    def nx(self) -> int:
        return len(self.x_nodes) - 1

    @property
    def ny(self) -> int:
        return len(self.y_nodes) - 1

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny * self.nz

    def z_flat_nodes(self, top: float | None = None) -> np.ndarray:
        H = float(self.domain_top_m if top is None else top)
        return capped_z_nodes(self.first_cell_m, H, self.nz, self.max_dz_m)

    def summary(self) -> str:
        x0, x1, y0, y1 = self.domain_bounds
        dim = "2D" if self.is_2d else "3D"
        return (
            f"{dim} {self.vertical_coord} domain {(x1 - x0) / 1000:.1f} x {(y1 - y0) / 1000:.1f} x "
            f"{self.domain_top_m / 1000:.1f} km, cells {self.nx} x {self.ny} x {self.nz} = "
            f"{self.n_cells / 1e6:.3f} M (dx={self.dx:g} m)"
        )


def _sinh_decay(zf: np.ndarray, H: float, s: float) -> np.ndarray:
    """Smooth SLEVE decay weight b(zf) = sinh((H - zf)/s) / sinh(H/s), b(0)=1, b(H)=0."""
    # Computed via exponentials so large H/s never overflows float64.
    u = np.clip((H - zf) / max(s, 1.0), 0.0, None)
    um = H / max(s, 1.0)
    num = np.exp(u - um) * (1.0 - np.exp(-2.0 * u))
    den = 1.0 - np.exp(-2.0 * um)
    out = num / max(den, 1e-15)
    out[0] = 1.0
    out[-1] = 0.0
    return out


def _split_terrain_sleve(geom: StratifiedGeometry, h_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose terrain h = h1 (smooth large-scale) + h2 (small-scale ridges)."""
    if geom.sleve_filter_m <= 0 or np.allclose(h_nodes, 0.0):
        return h_nodes.copy(), np.zeros_like(h_nodes)
    # Use dx as filter grid spacing scale (conservative in stretched buffers where h ~ 0).
    sig_x = geom.sleve_filter_m / max(geom.dx, 1.0)
    if geom.is_2d:
        h1_1d = ndimage.gaussian_filter1d(h_nodes[0], sigma=sig_x, mode="nearest")
        h1 = np.broadcast_to(h1_1d[None, :], h_nodes.shape).copy()
    else:
        h1 = ndimage.gaussian_filter(h_nodes, sigma=(sig_x, sig_x), mode="nearest")
    # Preserve exact zero elevation on boundaries where h_nodes == 0.
    h1 = np.where(np.abs(h_nodes) < 1e-9, 0.0, h1)
    h2 = h_nodes - h1
    return h1, h2


def sigma_mesh_points(geom: StratifiedGeometry, h_nodes: np.ndarray, top: float | None = None) -> np.ndarray:
    """Linear Gal-Chen/sigma terrain-following nodes, shape (nz+1, ny+1, nx+1, 3)."""
    H = float(geom.domain_top_m if top is None else top)
    zf = geom.z_flat_nodes(H)
    h = np.asarray(h_nodes, dtype=np.float64)
    X = np.broadcast_to(geom.x_nodes[None, None, :], (len(zf), *h.shape))
    Y = np.broadcast_to(geom.y_nodes[None, :, None], (len(zf), *h.shape))
    Z = zf[:, None, None] + h[None] * (1.0 - zf[:, None, None] / H)
    return np.stack([X, Y, Z], axis=-1)


def sleve_mesh_points(
    geom: StratifiedGeometry,
    h_nodes: np.ndarray,
    top: float | None = None,
    s1: float | None = None,
    s2: float | None = None,
    h_smooth: np.ndarray | None = None,
) -> np.ndarray:
    """SLEVE terrain-following nodes (Schar et al. 2002), shape (nz+1, ny+1, nx+1, 3)."""
    H = float(geom.domain_top_m if top is None else top)
    zf = geom.z_flat_nodes(H)
    h = np.asarray(h_nodes, dtype=np.float64)
    s1_m = float(geom.sleve_s1_m if s1 is None else s1)
    s2_m = float(geom.sleve_s2_m if s2 is None else s2)
    if h_smooth is None:
        h1, h2 = _split_terrain_sleve(geom, h)
    else:
        h1 = np.asarray(h_smooth, dtype=np.float64)
        h2 = h - h1
    b1 = _sinh_decay(zf, H, s1_m)
    b2 = _sinh_decay(zf, H, s2_m)
    Z = zf[:, None, None] + h1[None] * b1[:, None, None] + h2[None] * b2[:, None, None]
    if np.min(np.diff(Z, axis=0)) <= 0.0:
        raise ValueError(
            f"SLEVE mesh inverted (dz <= 0) for max(h)={h.max():.1f} m with s1={s1_m}, s2={s2_m}, H={H}"
        )
    X = np.broadcast_to(geom.x_nodes[None, None, :], (len(zf), *h.shape))
    Y = np.broadcast_to(geom.y_nodes[None, :, None], (len(zf), *h.shape))
    return np.stack([X, Y, Z], axis=-1)


def build_mesh_points(geom: StratifiedGeometry, h_nodes: np.ndarray, top: float | None = None) -> np.ndarray:
    """Dispatch to SLEVE or linear sigma according to geom.vertical_coord."""
    if geom.vertical_coord == "sleve":
        return sleve_mesh_points(geom, h_nodes, top=top)
    if geom.vertical_coord == "sigma":
        return sigma_mesh_points(geom, h_nodes, top=top)
    raise ValueError(f"unknown vertical_coord: {geom.vertical_coord}")


def cell_centres_from_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (xc, yc, zc, agl) cell-centre arrays of shape (nz, ny, nx) from node points."""
    # Average the 8 corners of each hexahedron.
    c = 0.125 * (
        pts[:-1, :-1, :-1] + pts[:-1, :-1, 1:] + pts[:-1, 1:, :-1] + pts[:-1, 1:, 1:]
        + pts[1:, :-1, :-1] + pts[1:, :-1, 1:] + pts[1:, 1:, :-1] + pts[1:, 1:, 1:]
    )
    hg = 0.25 * (
        pts[0, :-1, :-1, 2] + pts[0, :-1, 1:, 2] + pts[0, 1:, :-1, 2] + pts[0, 1:, 1:, 2]
    )
    agl = c[..., 2] - hg[None, :, :]
    return c[..., 0], c[..., 1], c[..., 2], agl


def patch_face_z(pts: np.ndarray, patch: str) -> np.ndarray:
    """Face-centre z elevations on inlet (i=0) or outlet (i=nx) in (nz, ny) grid order."""
    if patch == "inlet":
        p = pts[:, :, 0, 2]
    elif patch == "outlet":
        p = pts[:, :, -1, 2]
    else:
        raise ValueError(f"unsupported vertical patch: {patch}")
    return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:])


def block_mesh_dict_v2(nx: int, ny: int, nz: int, is_2d: bool = False) -> str:
    """OpenFOAM blockMeshDict with 'empty' sides for 2D or 'symmetry' sides for 3D."""
    sides_type = "empty" if is_2d else "symmetry"
    return f"""
scale 1;
vertices
(
    (0 0 0) ({nx} 0 0) ({nx} {ny} 0) (0 {ny} 0)
    (0 0 {nz}) ({nx} 0 {nz}) ({nx} {ny} {nz}) (0 {ny} {nz})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet  {{ type patch;    faces ((0 4 7 3)); }}
    outlet {{ type patch;    faces ((2 6 5 1)); }}
    ground {{ type wall;     faces ((0 3 2 1)); }}
    top    {{ type patch;    faces ((4 5 6 7)); }}
    sides  {{ type {sides_type}; faces ((1 5 4 0) (3 7 6 2)); }}
);
mergePatchPairs ();
"""


def make_topology_v2(geom: StratifiedGeometry, topo_dir: Path, env: dict) -> dict:
    """Create shared integer-box polyMesh and save ground/inlet/outlet face orderings."""
    meta_path = topo_dir / "topology.json"
    want = dict(nx=geom.nx, ny=geom.ny, nz=geom.nz, is_2d=geom.is_2d)
    if (
        meta_path.exists()
        and (topo_dir / GROUND_ORDER).exists()
        and (topo_dir / INLET_ORDER).exists()
        and (topo_dir / OUTLET_ORDER).exists()
    ):
        meta = json.loads(meta_path.read_text())
        if all(meta.get(k) == v for k, v in want.items()) and meta.get("ordering_ok"):
            return meta

    topo_dir.mkdir(parents=True, exist_ok=True)
    foamio.write_dict(
        topo_dir / "system/controlDict",
        "controlDict",
        control_dict("blockMesh", 1, 1, libs=False),
    )
    foamio.write_dict(
        topo_dir / "system/blockMeshDict",
        "blockMeshDict",
        block_mesh_dict_v2(geom.nx, geom.ny, geom.nz, is_2d=geom.is_2d),
    )
    foamio.write_dict(
        topo_dir / "system/fvSchemes",
        "fvSchemes",
        "ddtSchemes{default steadyState;} gradSchemes{default Gauss linear;} "
        "divSchemes{default none;} laplacianSchemes{default Gauss linear corrected;} "
        "interpolationSchemes{default linear;} snGradSchemes{default corrected;}",
    )
    foamio.write_dict(topo_dir / "system/fvSolution", "fvSolution", "")
    run(["blockMesh"], topo_dir, env, topo_dir / "log.blockMesh")
    run(
        ["postProcess", "-func", "writeCellCentres", "-constant"],
        topo_dir,
        env,
        topo_dir / "log.writeCellCentres",
    )

    nx, ny, nz = geom.nx, geom.ny, geom.nz
    cfile = next(p for p in (topo_dir / "constant/C", topo_dir / "0/C") if p.exists())
    C = foamio.read_internal_field(cfile, nx * ny * nz)
    cijk = np.floor(C).astype(np.int64)
    expect_c = cijk[:, 0] + nx * (cijk[:, 1] + ny * cijk[:, 2])
    cells_ok = bool(np.array_equal(expect_c, np.arange(len(C))))

    # Ground patch faces -> flattened (ny, nx) index j * nx + i.
    Cg = foamio.read_patch_field(cfile, "ground").reshape(-1, 3)
    gi, gj = np.floor(Cg[:, 0]).astype(np.int64), np.floor(Cg[:, 1]).astype(np.int64)
    ground_order = gj * nx + gi
    ground_ok = bool(
        len(Cg) == nx * ny
        and np.allclose(Cg[:, 2], 0.0)
        and np.array_equal(np.sort(ground_order), np.arange(nx * ny))
    )
    np.save(topo_dir / GROUND_ORDER, ground_order)

    # Inlet & outlet faces -> flattened (nz, ny) index k * ny + j.
    def _vert_order(patch: str, expect_x: float) -> tuple[np.ndarray, bool]:
        Cp = foamio.read_patch_field(cfile, patch).reshape(-1, 3)
        pj = np.floor(Cp[:, 1]).astype(np.int64)
        pk = np.floor(Cp[:, 2]).astype(np.int64)
        order = pk * ny + pj
        ok = bool(
            len(Cp) == nz * ny
            and np.allclose(Cp[:, 0], expect_x)
            and np.array_equal(np.sort(order), np.arange(nz * ny))
        )
        return order, ok

    inlet_order, inlet_ok = _vert_order("inlet", 0.0)
    outlet_order, outlet_ok = _vert_order("outlet", float(nx))
    np.save(topo_dir / INLET_ORDER, inlet_order)
    np.save(topo_dir / OUTLET_ORDER, outlet_order)

    meta = dict(
        want,
        cells_ok=cells_ok,
        ground_ok=ground_ok,
        inlet_ok=inlet_ok,
        outlet_ok=outlet_ok,
        ordering_ok=cells_ok and ground_ok and inlet_ok and outlet_ok,
        n_cells=len(C),
    )
    if not meta["ordering_ok"]:
        raise RuntimeError(f"unexpected v2 blockMesh ordering: {meta}")
    for f in ("0/C", "0/Cx", "0/Cy", "0/Cz", "constant/C", "constant/Cx", "constant/Cy", "constant/Cz"):
        (topo_dir / f).unlink(missing_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta
