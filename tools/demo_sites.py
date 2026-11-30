"""Wind maps of the trained model over a few well-known flying sites (figures for the README).

Two steps, because compute nodes have no internet access:

  # 1. login node: terrain (FABDEM, Copernicus 30 m where missing) and land cover (WorldCover)
  python tools/demo_sites.py fetch --out-dir $PROJECT/demo

  # 2. GPU node (hpc/demo_sites.slurm), or any machine with PyTorch: predict and plot
  python tools/demo_sites.py predict --out-dir $PROJECT/demo \
      --checkpoint $PROJECT/checkpoints/b2_e300_last/best.pt --figures docs/examples

The roughness map comes from the land cover (config `landcover.z0_table`), as in the
worldwide training data, so lakes are smooth and forests rough. Each figure shows the
speed-up at 10 m above ground for wind from N, E, S and W.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windsurrogate.config import load_config  # noqa: E402

# name: (title, lat, lon). The output square is centred on (lat, lon).
SITES = {
    "valle_de_bravo": ("Valle de Bravo, Mexico", 19.180, -100.130),
    "annecy": ("Annecy, France", 45.840, 6.200),
    "king_mountain": ("King Mountain, Idaho, USA", 43.767, -113.293),
}
DIRECTIONS = (0.0, 90.0, 180.0, 270.0)
DIR_NAMES = {0.0: "N", 90.0: "E", 180.0: "S", 270.0: "W"}


def _sites(names):
    unknown = [n for n in names if n not in SITES]
    if unknown:
        raise SystemExit(f"unknown site(s) {unknown}; known: {sorted(SITES)}")
    return names or list(SITES)


def crop_half(cfg, half_km: float) -> float:
    """Crop half-width: output square plus what its edge tiles read (a tile's core can start
    up to one core width outside the square, and its input reaches the context beyond)."""
    from windsurrogate.geometry import CaseGeometry
    geom = CaseGeometry.from_config(cfg)
    context = max(geom.input_upwind_px, geom.input_lateral_px, geom.input_downwind_px) * geom.dx
    return half_km * 1000.0 + geom.core_px * geom.dx + context + 1500.0


def cmd_fetch(args):
    from windsurrogate.crops import build_crop, save_crop
    from windsurrogate.sources import FabdemTiles, setup_gdal_env

    cfg = load_config(args.config)
    t = cfg["global"]["terrain"]
    setup_gdal_env()
    src = args.dem_source or t["dem_source"]
    fab = None
    if src == "fabdem":
        cache = Path(args.out_dir) / "tiles"
        fab = FabdemTiles(cache, order=t["fabdem_order"], mirror_template=t.get("fabdem_mirror"),
                          scratch=cache / "_zips")
    half = crop_half(cfg, args.half_km)
    for name in _sites(args.sites):
        title, lat, lon = SITES[name]
        out = Path(args.out_dir) / f"{name}.npz"
        if out.exists() and not args.force:
            print(f"{name}: {out} exists")
            continue
        crop = build_crop(lat, lon, half, float(t["crop_res"]), src, fab)
        save_crop(out, crop)
        print(f"{name}: {2 * half / 1000:.1f} km crop at {float(t['crop_res']):.0f} m, "
              f"source {crop['dem_source']}, {out}")


def cmd_predict(args):
    from windsurrogate.crops import load_crop, z0_lookup
    from windsurrogate.ml.infer import load_model, predict_map

    model, mcfg, dev = load_model(args.checkpoint, args.device)
    table = z0_lookup(mcfg)
    H = args.half_km * 1000.0
    heights = [int(h) for h in mcfg["output"]["heights_agl"]]
    fig_dir = Path(args.figures) if args.figures else None
    for name in _sites(args.sites):
        title = SITES[name][0]
        dem = load_crop(Path(args.out_dir) / f"{name}.npz", table)
        runs = {}
        for theta in DIRECTIONS:
            res = predict_map(model, mcfg, dev, dem, theta, bbox=(-H, -H, H, H))
            runs[theta] = res
            f = res["fields"]
            print(f"{name} wind from {DIR_NAMES[theta]}: speed-up at 10 m "
                  f"{np.percentile(f['speedup'][0], 1):.2f}-{np.percentile(f['speedup'][0], 99):.2f} (1-99 %), "
                  f"reversed flow on {100 * f['recirculation'][0].mean():.1f} % of the area, "
                  f"reference z0 {res['z0']:.3f} m", flush=True)
        keep = {}
        for theta, res in runs.items():
            d = DIR_NAMES[theta]
            for fld in ("u_east", "v_north", "w", "speedup", "recirculation"):
                keep[f"{fld}_{d}"] = res["fields"][fld].astype(np.float16)
        np.savez_compressed(Path(args.out_dir) / f"{name}_pred.npz", terrain=runs[0.0]["terrain"],
                            logz0=runs[0.0]["logz0"], heights=np.array(heights), dx=mcfg["geometry"]["dx"],
                            meta=json.dumps(dict(site=name, title=title, lat=SITES[name][1], lon=SITES[name][2],
                                                 checkpoint=str(args.checkpoint), crs=dem.crs)), **keep)
        if fig_dir:
            fig_dir.mkdir(parents=True, exist_ok=True)
            png = plot_site(runs, title, H, fig_dir / f"{name}.png", float(mcfg["geometry"]["dx"]))
            print(f"{name}: {png}")


def hillshade(h: np.ndarray, dx: float, azimuth: float = 315.0, altitude: float = 45.0) -> np.ndarray:
    gy, gx = np.gradient(h, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)        # rows run north -> south
    az, alt = np.radians(360.0 - azimuth + 90.0), np.radians(altitude)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)


def plot_site(runs: dict, title: str, H: float, out_png: Path, dx: float) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    first = runs[DIRECTIONS[0]]
    terrain, logz0 = first["terrain"], first["logz0"]
    n = terrain.shape[0]
    km = H / 1000.0
    ext = (-km, km, -km, km)
    x = np.linspace(-km, km, terrain.shape[1])
    y = np.linspace(km, -km, n)
    shade = hillshade(terrain, dx)
    norm = TwoSlopeNorm(vmin=0.3, vcenter=1.0, vmax=1.7)
    fig, axes = plt.subplots(2, 2, figsize=(11, 11.6), constrained_layout=True)
    for ax, theta in zip(axes.ravel(), DIRECTIONS):
        f = runs[theta]["fields"]
        ax.imshow(shade, extent=ext, cmap="gray", vmin=-0.3, vmax=1.2)
        im = ax.imshow(f["speedup"][0], extent=ext, cmap="RdBu_r", norm=norm, alpha=0.72)
        ax.contour(x, y, terrain, levels=np.arange(0, 6000, 250), colors="k", linewidths=0.3, alpha=0.45)
        if logz0 is not None and (logz0 < -3.0).any():
            ax.contour(x, y, (logz0 < -3.0).astype(float), levels=[0.5], colors="navy", linewidths=0.9)
        if f["recirculation"][0].any():
            ax.contourf(x, y, f["recirculation"][0], levels=[0.5, 1.5], colors="none", hatches=["////"])
            ax.contour(x, y, f["recirculation"][0], levels=[0.5], colors="k", linewidths=0.7)
        s = max(1, n // 22)
        sl = (slice(s // 2, None, s), slice(s // 2, None, s))
        XX, YY = np.meshgrid(x, y)
        ax.quiver(XX[sl], YY[sl], f["u_east"][0][sl], f["v_north"][0][sl], color="k", width=0.0025,
                  scale=float(np.percentile(f["speed"][0], 50)) * 30, alpha=0.8)
        ax.plot(0, 0, marker="+", color="k", ms=10, mew=1.5)
        ax.set_title(f"wind from {DIR_NAMES[theta]}", fontsize=12)
        ax.set_xlim(-km, km)
        ax.set_ylim(-km, km)
        ax.set_xlabel("km east")
        ax.set_ylabel("km north")
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.6, aspect=40, pad=0.02)
    cb.set_label("speed-up at 10 m above ground (wind speed / undisturbed wind over flat ground "
                 "with the area's mean roughness)")
    fig.suptitle(f"{title}: predicted near-surface wind\nhatched = reversed flow (rotor / recirculation), "
                 "blue line = lake shore, grey lines = 250 m contours", fontsize=12)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
    # 256-colour palette: a third of the size, small enough for the repository.
    from PIL import Image
    with Image.open(out_png) as im:
        im.convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT).save(out_png, optimize=True)
    return out_png


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", default=None,
                    help="YAML merged over config/default.yaml (fetch only; predict uses the checkpoint's)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, func in (("fetch", cmd_fetch), ("predict", cmd_predict)):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", required=True, help="crops and predictions (not for the repository)")
        p.add_argument("--sites", nargs="*", default=[], help=f"default: all of {sorted(SITES)}")
        p.add_argument("--half-km", type=float, default=15.0, help="half width of the output square")
        p.set_defaults(func=func)
        if name == "fetch":
            p.add_argument("--dem-source", choices=("fabdem", "copernicus30"), default=None,
                           help="default: global.terrain.dem_source of the configuration")
            p.add_argument("--force", action="store_true", help="fetch again even if the crop exists")
        else:
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--figures", default=None, help="folder for the PNG figures, e.g. docs/examples")
            p.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
