"""Benchmark wind_surrogator against WindNinja (COM and CFD solvers) at Big Southern Butte.

Big Southern Butte, Idaho (43.396 N, 113.022 W) is an isolated ~800 m volcanic dome on the
Snake River Plain held out in the worldwide dataset test split (config/sites.yaml: 12 km
site radius + 12 km split buffer = 24 km with zero training cases). Surface wind observations
come from the public USFS Missoula Fire Sciences Laboratory campaign archive on Zenodo
(DOI 10.5281/zenodo.8226638, Butler et al. / Wagenbrenner et al.), measured at 3 m AGL.

Workflow on Borah (compute nodes have no internet access):

  # 0. Once, on a compute session with internet (dev-session): build the WindNinja SIF
  PROJECT=$PROJECT bash hpc/setup_windninja.sh

  # 1. Login node: fetch Zenodo observations + FABDEM/WorldCover terrain (20 x 20 km, UTM 12N)
  python tools/benchmark_windninja.py fetch --out-dir $PROJECT/bench_bsb \
      --cases-jsonl $PROJECT/cases.jsonl

  # 2a. GPU node: wind_surrogator predictions (and optional CPU timing baseline)
  MODE=surrogate PROJECT=$PROJECT RUN=b2_e300_last sbatch -p gpu-l40 --gres=gpu:L40:1 \
      hpc/benchmark_windninja.slurm

  # 2b. CPU node: WindNinja Conservation of Mass (momentum_flag = false)
  MODE=com PROJECT=$PROJECT sbatch -p bsudfq hpc/benchmark_windninja.slurm

  # 2c. CPU node array: WindNinja CFD Momentum (momentum_flag = true, NinjaFOAM)
  MODE=cfd NUM_SHARDS=6 PROJECT=$PROJECT sbatch -p bsudfq --array=0-5 \
      hpc/benchmark_windninja.slurm

  # 3. Separate head-to-head reports and figures (vs COM and vs CFD)
  python tools/benchmark_windninja.py report --out-dir $PROJECT/bench_bsb
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from windsurrogate.config import load_config  # noqa: E402
from windsurrogate.foamcase import inflow_profile  # noqa: E402
from windsurrogate.globalsample import km_between  # noqa: E402

BSB_LAT = 43.396
BSB_LON = -113.022
BSB_CRS = "EPSG:32612"           # UTM Zone 12N (central meridian -111 deg)
ZENODO_BSB_URL = "https://zenodo.org/api/records/8226638/files/bsb.zip/content"
MPH_TO_MPS = 1609.344 / 3600.0   # bsb.sqlite stores Wind_speed and Wind_gust in mph
Z_OBS_M = 3.0                    # cup-and-vane sensor height above ground (m)


# --------------------------------------------------------------------------- coordinates & leakage
def lonlat_to_utm12n(lon, lat):
    """Project WGS84 (lon, lat) in degrees to EPSG:32612 (easting, northing) in metres."""
    lon_arr, lat_arr = np.asarray(lon, float), np.asarray(lat, float)
    try:
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", BSB_CRS, always_xy=True)
        e, n = tr.transform(lon_arr, lat_arr)
        return np.asarray(e, float), np.asarray(n, float)
    except ImportError:
        # Exact Snyder / Karney series to O(e^6) for WGS84 UTM Zone 12N (sub-cm over Idaho).
        a = 6378137.0
        f = 1.0 / 298.257223563
        e2 = f * (2.0 - f)
        ep2 = e2 / (1.0 - e2)
        k0 = 0.9996
        phi = np.radians(lat_arr)
        lam = np.radians(lon_arr - (-111.0))
        sinp, cosp, tanp = np.sin(phi), np.cos(phi), np.tan(phi)
        N = a / np.sqrt(1.0 - e2 * sinp * sinp)
        T = tanp * tanp
        C = ep2 * cosp * cosp
        A = cosp * lam
        M = a * (
            (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * phi
            - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * np.sin(2.0 * phi)
            + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * np.sin(4.0 * phi)
            - (35.0 * e2**3 / 3072.0) * np.sin(6.0 * phi)
        )
        easting = 500000.0 + k0 * N * (
            A + (1.0 - T + C) * A**3 / 6.0
            + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
        )
        northing = k0 * (
            M + N * tanp * (
                A**2 / 2.0 + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
                + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
            )
        )
        return easting, northing


def check_no_leakage(cases_jsonl: Path, lat: float = BSB_LAT, lon: float = BSB_LON,
                     min_train_dist_km: float = 20.0) -> dict:
    """Verify that no training case in cases.jsonl falls closer than min_train_dist_km."""
    nearest_train = float("inf")
    n_train = 0
    n_test_near = 0
    with open(cases_jsonl) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "lat" not in rec or "lon" not in rec:
                continue
            d = float(km_between(lat, lon, float(rec["lat"]), float(rec["lon"])))
            if rec.get("split") == "train":
                n_train += 1
                if d < nearest_train:
                    nearest_train = d
            elif rec.get("split") == "test" and d <= min_train_dist_km:
                n_test_near += 1
    if nearest_train < min_train_dist_km:
        raise ValueError(
            f"Training data leakage: nearest train case is {nearest_train:.2f} km from "
            f"({lat:.3f}, {lon:.3f}), below required {min_train_dist_km:.1f} km"
        )
    return {"nearest_train_km": nearest_train, "n_train": n_train, "n_test_near": n_test_near}


# --------------------------------------------------------------------------- vector & log-profile helpers
def speed_dir_to_uv(speed, dir_from_deg):
    """Meteorological (speed, direction wind blows FROM in deg) -> (u_east, v_north)."""
    rad = np.radians(np.asarray(dir_from_deg, float))
    spd = np.asarray(speed, float)
    return -spd * np.sin(rad), -spd * np.cos(rad)


def uv_to_speed_dir(u_east, v_north):
    """(u_east, v_north) -> (speed, direction wind blows FROM in [0, 360) deg)."""
    u, v = np.asarray(u_east, float), np.asarray(v_north, float)
    spd = np.hypot(u, v)
    ang = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return spd, ang


def circular_abs_diff_deg(a_deg, b_deg):
    """Shortest angular difference |a - b| in [0, 180] degrees."""
    d = np.abs(np.asarray(a_deg, float) - np.asarray(b_deg, float)) % 360.0
    return np.minimum(d, 360.0 - d)


def log_height_factor(z_from: float, z_to: float, z0: np.ndarray) -> np.ndarray:
    """Neutral log-law ratio U(z_to) / U(z_from) using inflow_profile's ln((z + z0) / z0)."""
    z0_c = np.clip(np.asarray(z0, float), 1e-4, 2.0)
    return np.log((z_to + z0_c) / z0_c) / np.log((z_from + z0_c) / z0_c)


def uref_from_ref_obs(cfg, u_obs_mps: float, z_obs: float = Z_OBS_M,
                      z0_ref: float = 0.03, z0_area: float = 0.03) -> float:
    """Reference wind at cfg['flow']['Zref'] over z0_area that corresponds to u_obs_mps at
    (z_obs, z0_ref) on flat upwind ground.

    In predict_map(), a tile whose upwind roughness is z0_ref is rescaled by U_in(z, z0_ref)
    so on flat ground at R2 its 10 m speed equals U_in(10 m, z0_ref) * (uref / Uref_cfg).
    Setting uref with U_in(z_obs, z0_ref) makes the flat-ground 3 m speed at R2 match u_obs_mps.
    """
    u_in_obs = float(inflow_profile(cfg, float(z0_ref), np.array([z_obs]))[0][0])
    return float(u_obs_mps) * float(cfg["flow"]["Uref"]) / max(u_in_obs, 1e-6)


# --------------------------------------------------------------------------- SQLite observations
def _vector_window_stats(speeds_mps: np.ndarray, dirs_deg: np.ndarray) -> dict:
    u, v = speed_dir_to_uv(speeds_mps, dirs_deg)
    um, vm = float(np.mean(u)), float(np.mean(v))
    spd, wdir = uv_to_speed_dir(um, vm)
    rad = np.radians(dirs_deg)
    r_bar = min(1.0, float(math.hypot(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad))))))
    dir_std = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(r_bar, 1e-8)))))
    return {
        "speed_mps": float(spd),
        "scalar_speed_mps": float(np.mean(speeds_mps)),
        "dir_deg": float(wdir),
        "u_east": um,
        "v_north": vm,
        "dir_std_deg": float(dir_std),
    }


def extract_neutral_events(
    db_path: Path,
    ref_station: str = "R2",
    eval_bbox: tuple[float, float, float, float] | None = None,
    min_ref_speed_mps: float = 6.0,
    max_dir_std_deg: float = 15.0,
    window_minutes: int = 10,
    min_samples: int = 16,
    min_station_frac: float = 0.5,
    min_gap_hours: float = 2.0,
    n_events: int = 24,
    n_sectors: int = 8,
) -> tuple[list[dict], list[dict]]:
    """Extract campaign 3-m stations and stratified high-wind neutral 10-min events from bsb.sqlite."""
    if window_minutes != 10:
        raise ValueError("only 10-minute windows are supported for indexed timestamp bucketing")

    con = sqlite3.connect(db_path)
    try:
        cur = con.cursor()
        # Only 3-m campaign cup-and-vane stations carry Datalogger_id LIKE 'bsb_%'
        # (excludes distant INL mesonet towers whose Datalogger_id is NULL).
        cur.execute(
            "SELECT Plot_id, Datalogger_id, Longitude, Latitude FROM PLOT_LOCATION "
            "WHERE Datalogger_id IS NOT NULL AND LOWER(Datalogger_id) LIKE 'bsb_%' "
            "ORDER BY Plot_id"
        )
        stations = []
        for pid, dlog, lon, lat in cur.fetchall():
            lon_f, lat_f = float(lon), float(lat)
            if not (-115.0 <= lon_f <= -111.0 and 42.5 <= lat_f <= 44.5):
                continue
            e, n = lonlat_to_utm12n(lon_f, lat_f)
            e_f, n_f = float(e), float(n)
            if eval_bbox is not None:
                xmin, ymin, xmax, ymax = eval_bbox
                if not (xmin <= e_f <= xmax and ymin <= n_f <= ymax):
                    continue
            stations.append({
                "plot_id": str(pid),
                "datalogger_id": str(dlog),
                "lon": lon_f,
                "lat": lat_f,
                "e": e_f,
                "n": n_f,
                "is_ref": str(pid) == ref_station,
            })

        if not any(s["is_ref"] for s in stations):
            raise ValueError(f"reference station {ref_station!r} not found among campaign stations")
        target_stations = [s for s in stations if not s["is_ref"]]
        if not target_stations:
            raise ValueError("no target stations found inside evaluation bounds")

        # Stage 1: scan only the reference station (uses PRIMARY KEY (Plot_id, Date_time)).
        cur.execute(
            "SELECT Date_time, Wind_speed, Wind_dir FROM MEAN_FLOW_OBS "
            "WHERE Plot_id = ? AND Quality = 'OK' AND Wind_speed IS NOT NULL AND Wind_dir IS NOT NULL "
            "ORDER BY Date_time",
            (ref_station,),
        )
        buckets: dict[str, list[tuple[float, float]]] = {}
        for dt_str, spd_mph, wdir in cur.fetchall():
            spd_mps = float(spd_mph) * MPH_TO_MPS
            wd = float(wdir)
            if not (0.0 <= spd_mps < 75.0 and 0.0 <= wd <= 360.0):
                continue
            key = dt_str[:15] + "0:00"
            buckets.setdefault(key, []).append((spd_mps, wd % 360.0))

        candidates = []
        for win_start, samples in buckets.items():
            if len(samples) < min_samples:
                continue
            arr = np.asarray(samples, float)
            st = _vector_window_stats(arr[:, 0], arr[:, 1])
            if st["speed_mps"] >= min_ref_speed_mps and st["dir_std_deg"] <= max_dir_std_deg:
                dt0 = datetime.strptime(win_start, "%Y-%m-%d %H:%M:%S")
                candidates.append({"window_start": win_start, "dt": dt0, **st})

        # Temporal de-clustering: keep strongest windows at least min_gap_hours apart.
        candidates.sort(key=lambda c: (-c["speed_mps"], c["window_start"]))
        spaced: list[dict] = []
        gap_s = min_gap_hours * 3600.0
        for cand in candidates:
            if all(abs((cand["dt"] - kept["dt"]).total_seconds()) >= gap_s for kept in spaced):
                spaced.append(cand)

        # Stratified round-robin across compass sectors so multiple wind directions are covered.
        sector_w = 360.0 / n_sectors
        by_sector: list[list[dict]] = [[] for _ in range(n_sectors)]
        for cand in spaced:
            sec = int(cand["dir_deg"] // sector_w) % n_sectors
            by_sector[sec].append(cand)

        ordered_cands: list[dict] = []
        round_idx = 0
        while any(round_idx < len(lst) for lst in by_sector):
            for sec in range(n_sectors):
                if round_idx < len(by_sector[sec]):
                    ordered_cands.append(by_sector[sec][round_idx])
            round_idx += 1

        # Stage 2: indexed 10-minute lookups per target station only for candidate windows.
        min_targets = max(1, int(math.ceil(min_station_frac * len(target_stations))))
        events: list[dict] = []
        for cand in ordered_cands:
            if len(events) >= n_events:
                break
            t0 = cand["window_start"]
            t1 = (cand["dt"] + timedelta(minutes=window_minutes) - timedelta(seconds=1)).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            obs_map: dict[str, dict] = {}
            for stn in target_stations:
                pid = stn["plot_id"]
                cur.execute(
                    "SELECT Wind_speed, Wind_dir FROM MEAN_FLOW_OBS "
                    "WHERE Plot_id = ? AND Date_time BETWEEN ? AND ? "
                    "AND Quality = 'OK' AND Wind_speed IS NOT NULL AND Wind_dir IS NOT NULL",
                    (pid, t0, t1),
                )
                pts = [
                    (float(s) * MPH_TO_MPS, float(d) % 360.0)
                    for s, d in cur.fetchall()
                    if 0.0 <= float(s) * MPH_TO_MPS < 75.0 and 0.0 <= float(d) <= 360.0
                ]
                if len(pts) >= min_samples:
                    arr = np.asarray(pts, float)
                    obs_map[pid] = _vector_window_stats(arr[:, 0], arr[:, 1])
            if len(obs_map) >= min_targets:
                events.append({
                    "window_start": t0,
                    "ref_station": ref_station,
                    "ref_speed_mps": cand["speed_mps"],
                    "ref_dir_deg": cand["dir_deg"],
                    "ref_dir_std_deg": cand["dir_std_deg"],
                    "n_stations": len(obs_map),
                    "obs": obs_map,
                })

        events.sort(key=lambda e: e["window_start"])
        for i, ev in enumerate(events):
            ev["event_id"] = f"bsb_{i:02d}"
        return stations, events
    finally:
        con.close()


# --------------------------------------------------------------------------- terrain fetch (UTM 12N)
def fetch_bsb_terrain(cfg, out_dir: Path, half_km: float = 10.0, res: float = 30.0,
                      dem_source: str | None = None, force: bool = False) -> tuple[Path, Path, tuple]:
    """Build BSB elevation + WorldCover in EPSG:32612: master .npz (with surrogate margin)
    and exact 20x20 km GeoTIFF for WindNinja."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.fill import fillnodata
    from rasterio.transform import from_origin
    from pyproj import Transformer

    from windsurrogate.crops import WATER_CLASS, _warp_into, z0_lookup
    from windsurrogate.geometry import CaseGeometry
    from windsurrogate import sources
    from windsurrogate.sources import FabdemTiles, cop_tile_url, setup_gdal_env, tiles_1deg, tiles_3deg, vsicurl

    ec, nc = lonlat_to_utm12n(BSB_LON, BSB_LAT)
    ec_snap = round(float(ec) / res) * res
    nc_snap = round(float(nc) / res) * res
    half_eval = round((half_km * 1000.0) / res) * res
    eval_bbox = (ec_snap - half_eval, nc_snap - half_eval, ec_snap + half_eval, nc_snap + half_eval)

    master_npz = out_dir / "bsb_master.npz"
    wn_tif = out_dir / "bsb_dem_20km.tif"
    if master_npz.exists() and wn_tif.exists() and not force:
        return master_npz, wn_tif, eval_bbox

    geom = CaseGeometry.from_config(cfg)
    context = max(geom.input_upwind_px, geom.input_lateral_px, geom.input_downwind_px) * geom.dx
    margin = math.ceil((geom.core_px * geom.dx + context + 1500.0) / res) * res
    half_full = half_eval + margin
    x0, y0 = ec_snap - half_full, nc_snap + half_full
    n_px = int(round(2.0 * half_full / res))
    transform = from_origin(x0, y0, res, res)

    tr = Transformer.from_crs(BSB_CRS, "EPSG:4326", always_xy=True)
    s = np.linspace(x0, x0 + 2.0 * half_full, 21)
    sy = np.linspace(y0 - 2.0 * half_full, y0, 21)
    xs = np.concatenate([s, s, np.full_like(s, s[0]), np.full_like(s, s[-1])])
    ys = np.concatenate([np.full_like(sy, sy[0]), np.full_like(sy, sy[-1]), sy, sy])
    lons, lats = tr.transform(xs, ys)
    ll_bounds = (float(lons.min()) - 0.02, float(lats.min()) - 0.02,
                 float(lons.max()) + 0.02, float(lats.max()) + 0.02)

    setup_gdal_env()
    tcfg = cfg["global"]["terrain"]
    src = dem_source or tcfg["dem_source"]
    fab = None
    if src == "fabdem":
        cache = out_dir / "tiles"
        fab = FabdemTiles(cache, order=tcfg["fabdem_order"], mirror_template=tcfg.get("fabdem_mirror"),
                          scratch=cache / "_zips")

    dem = np.full((n_px, n_px), np.nan, np.float32)
    for la, lo in tiles_1deg(ll_bounds):
        path = None
        if src == "fabdem" and fab is not None:
            try:
                p = fab.get(la, lo)
                if p is not None:
                    path = str(p)
            except Exception:  # noqa: BLE001
                if not tcfg.get("fallback_copernicus", True):
                    raise
        if path is None:
            path = vsicurl(cop_tile_url(la, lo, 30))
        _warp_into(dem, path, transform, BSB_CRS, Resampling.bilinear, np.nan)

    holes = ~np.isfinite(dem)
    if holes.all():
        raise RuntimeError("failed to fetch elevation tiles around Big Southern Butte")
    if holes.any():
        dem = fillnodata(np.where(holes, 0.0, dem), mask=(~holes).astype(np.uint8), max_search_distance=100)
        dem[~np.isfinite(dem)] = float(np.nanmedian(dem))

    lc = np.zeros((n_px, n_px), np.uint8)
    for t in tiles_3deg(ll_bounds):
        _warp_into(lc, vsicurl(sources.worldcover_url(t)), transform, BSB_CRS, Resampling.mode, 0)
    lc[(lc == 0) & holes] = WATER_CLASS
    table = z0_lookup(cfg)
    logz0 = np.log10(table[lc]).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = master_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        dem=dem.astype(np.float32),
        logz0=logz0,
        lc=lc,
        x0=np.float64(x0),
        y0=np.float64(y0),
        res=np.float64(res),
        crs=np.array(BSB_CRS),
        eval_bbox=np.asarray(eval_bbox, np.float64),
    )
    os.replace(tmp_npz, master_npz)

    # Exact 20 x 20 km crop for WindNinja (finite nodata=-9999 required by WindNinja_cli).
    c0 = int(round((eval_bbox[0] - x0) / res))
    r0 = int(round((y0 - eval_bbox[3]) / res))
    n_eval = int(round((eval_bbox[2] - eval_bbox[0]) / res))
    dem_wn = dem[r0:r0 + n_eval, c0:c0 + n_eval].astype(np.float32)
    tmp_tif = wn_tif.with_suffix(".part.tif")
    with rasterio.open(
        tmp_tif, "w", driver="GTiff", height=n_eval, width=n_eval, count=1, dtype="float32",
        crs=BSB_CRS, transform=from_origin(eval_bbox[0], eval_bbox[3], res, res),
        nodata=-9999.0, compress="deflate",
    ) as ds:
        ds.write(dem_wn, 1)
    os.replace(tmp_tif, wn_tif)
    return master_npz, wn_tif, eval_bbox


def download_zenodo_bsb(out_dir: Path, url: str = ZENODO_BSB_URL, force: bool = False) -> Path:
    """Download bsb.zip from Zenodo and extract bsb.sqlite."""
    db_path = out_dir / "bsb.sqlite"
    if db_path.exists() and not force:
        return db_path
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "bsb.zip"
    if not zip_path.exists() or force:
        tmp_zip = zip_path.with_suffix(".part.zip")
        print(f"downloading {url} -> {zip_path}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_zip, "wb") as out_fh:
            shutil.copyfileobj(resp, out_fh, length=1024 * 1024)
        os.replace(tmp_zip, zip_path)
    print(f"extracting bsb.sqlite from {zip_path}", flush=True)
    tmp_db = db_path.with_suffix(".part.sqlite")
    with zipfile.ZipFile(zip_path) as zf, zf.open("bsb.sqlite") as src, open(tmp_db, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1024 * 1024)
    os.replace(tmp_db, db_path)
    return db_path


# --------------------------------------------------------------------------- WindNinja runner & ASCII I/O
def format_windninja_cfg(
    elevation_file: Path,
    output_path: Path,
    speed_mps: float,
    direction_deg: float,
    solver: str = "com",
    num_threads: int = 8,
    mesh_res_m: float = 50.0,
    vegetation: str = "grass",
    z_in_m: float = Z_OBS_M,
    z_out_m: float = Z_OBS_M,
    cfd_iters: int = 300,
) -> str:
    """Format a WindNinja_cli configuration file for COM or CFD (NinjaFOAM) runs."""
    if solver not in ("com", "cfd"):
        raise ValueError(f"unknown solver {solver!r}; expected 'com' or 'cfd'")
    lines = [
        f"num_threads = {int(num_threads)}",
        f"elevation_file = {elevation_file}",
        "initialization_method = domainAverageInitialization",
        f"input_speed = {float(speed_mps):.4f}",
        "input_speed_units = mps",
        f"input_direction = {float(direction_deg) % 360.0:.2f}",
        f"input_wind_height = {float(z_in_m):.2f}",
        "units_input_wind_height = m",
        f"vegetation = {vegetation}",
        f"mesh_resolution = {float(mesh_res_m):.2f}",
        "units_mesh_resolution = m",
        f"output_wind_height = {float(z_out_m):.2f}",
        "units_output_wind_height = m",
        "output_speed_units = mps",
        "write_ascii_output = true",
        "write_goog_output = false",
        "write_shapefile_output = false",
        "write_pdf_output = false",
        f"momentum_flag = {'true' if solver == 'cfd' else 'false'}",
    ]
    if solver == "cfd":
        lines.append(f"number_of_iterations = {int(cfd_iters)}")
    lines.append(f"output_path = {output_path}")
    return "\n".join(lines) + "\n"


def read_arc_ascii(path: Path) -> tuple[np.ndarray, dict]:
    """Read an Arc/Info ASCII grid (*_vel.asc, *_ang.asc) into a north-up float32 array."""
    hdr: dict[str, float] = {}
    data_lines: list[str] = []
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) == 2 and parts[0].lower() in {
                "ncols", "nrows", "xllcorner", "yllcorner", "xllcenter", "yllcenter",
                "cellsize", "nodata_value",
            }:
                hdr[parts[0].lower()] = float(parts[1])
            else:
                data_lines.append(s)
    ncols, nrows = int(round(hdr["ncols"])), int(round(hdr["nrows"]))
    cs = float(hdr["cellsize"])
    x0 = hdr["xllcorner"] if "xllcorner" in hdr else hdr["xllcenter"] - 0.5 * cs
    y_bot = hdr["yllcorner"] if "yllcorner" in hdr else hdr["yllcenter"] - 0.5 * cs
    y0 = y_bot + nrows * cs
    nodata = hdr.get("nodata_value", -9999.0)
    arr = np.fromstring(" ".join(data_lines), sep=" ", dtype=np.float32).reshape(nrows, ncols)
    arr = np.where(np.isclose(arr, nodata), np.nan, arr)
    return arr, {"x0": x0, "y0": y0, "res": cs, "nrows": nrows, "ncols": ncols}


def sample_grid_bilinear(grid: np.ndarray, meta: dict, easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
    """Bilinearly sample a north-up grid (west edge x0, north edge y0, pixel size res)."""
    fr = (meta["y0"] - np.asarray(northing, float)) / meta["res"] - 0.5
    fc = (np.asarray(easting, float) - meta["x0"]) / meta["res"] - 0.5
    return ndimage.map_coordinates(np.asarray(grid, np.float32), [fr, fc], order=1, mode="nearest")


def _resample_to_bbox(grid: np.ndarray, meta: dict, bbox: tuple, dx: float) -> np.ndarray:
    xmin, ymin, xmax, ymax = bbox
    ncol, nrow = int(round((xmax - xmin) / dx)), int(round((ymax - ymin) / dx))
    e = xmin + dx * (np.arange(ncol) + 0.5)
    n = ymax - dx * (np.arange(nrow) + 0.5)
    ee, nn = np.meshgrid(e, n)
    return sample_grid_bilinear(grid, meta, ee, nn).astype(np.float32)


# --------------------------------------------------------------------------- topographic zones & metrics
def classify_station_zones(dem: np.ndarray, meta: dict, easting: np.ndarray, northing: np.ndarray,
                           wind_from_deg: float) -> np.ndarray:
    """Classify each station into ('ridgetop', 'windward', 'lee', 'plain') for wind_from_deg."""
    res = float(meta["res"])
    smooth = ndimage.gaussian_filter(np.asarray(dem, np.float32), sigma=max(1.0, 100.0 / res))
    # rows run north -> south, so d/dn = -row_grad, d/de = +col_grad
    gr, gc = np.gradient(smooth, res)
    dh_de, dh_dn = gc, -gr
    broad = ndimage.gaussian_filter(smooth, sigma=max(2.0, 1000.0 / res))
    tpi = smooth - broad
    base_h = float(np.percentile(smooth, 20))
    relief = max(float(np.max(smooth)) - base_h, 1.0)

    h_pts = sample_grid_bilinear(smooth, meta, easting, northing)
    gx_pts = sample_grid_bilinear(dh_de, meta, easting, northing)
    gy_pts = sample_grid_bilinear(dh_dn, meta, easting, northing)
    tpi_pts = sample_grid_bilinear(tpi, meta, easting, northing)

    slope_deg = np.degrees(np.arctan(np.hypot(gx_pts, gy_pts)))
    # Unit vector towards which the wind blows:
    rad = math.radians(float(wind_from_deg))
    ew_e, ew_n = -math.sin(rad), -math.cos(rad)
    upslope = ew_e * gx_pts + ew_n * gy_pts
    prom = h_pts - base_h

    zones = []
    for h_prom, slp, tpi_v, up in zip(prom, slope_deg, tpi_pts, upslope):
        if h_prom > 0.80 * relief or (tpi_v > 60.0 and h_prom > 200.0 and abs(up) < 0.08):
            zones.append("ridgetop")
        elif slp < 3.0 and h_prom < 120.0:
            zones.append("plain")
        elif up > 0.0:
            zones.append("windward")
        else:
            zones.append("lee")
    return np.asarray(zones, dtype=object)


def _zone_metrics(u_obs, v_obs, u_pred, v_pred, ref_spd) -> dict:
    spd_o, dir_o = uv_to_speed_dir(u_obs, v_obs)
    spd_p, dir_p = uv_to_speed_dir(u_pred, v_pred)
    ds_err = (spd_p - ref_spd) / np.maximum(ref_spd, 0.5) - (spd_o - ref_spd) / np.maximum(ref_spd, 0.5)
    err_s = spd_p - spd_o
    vec_sq = (u_pred - u_obs) ** 2 + (v_pred - v_obs) ** 2
    calm_ok = spd_o >= 1.5
    ang_err = circular_abs_diff_deg(dir_p[calm_ok], dir_o[calm_ok]) if np.any(calm_ok) else np.array([np.nan])
    return {
        "n": int(len(u_obs)),
        "rmse_speed": float(np.sqrt(np.mean(err_s**2))),
        "mae_speed": float(np.mean(np.abs(err_s))),
        "bias_speed": float(np.mean(err_s)),
        "rmse_vector": float(np.sqrt(np.mean(vec_sq))),
        "rmse_speedup": float(np.sqrt(np.mean(ds_err**2))),
        "mae_dir_deg": float(np.nanmean(ang_err)),
        "rmse_dir_deg": float(np.sqrt(np.nanmean(ang_err**2))),
    }


def _bootstrap_paired_deltas(rows_by_event: list[dict], zone: str, n_boot: int, seed: int) -> dict:
    """Bootstrap 95 % CIs over events for (surrogate_metric - windninja_metric)."""
    ev_rows = [e for e in rows_by_event if np.any(e["zones"] == zone) or zone == "all"]
    if not ev_rows:
        return {}

    def _eval_subset(subset):
        uo, vo, us, vs, uw, vw, rspd = [], [], [], [], [], [], []
        for e in subset:
            m = np.ones(len(e["zones"]), bool) if zone == "all" else (e["zones"] == zone)
            if not np.any(m):
                continue
            uo.append(e["u_obs"][m])
            vo.append(e["v_obs"][m])
            us.append(e["u_sur"][m])
            vs.append(e["v_sur"][m])
            uw.append(e["u_wn"][m])
            vw.append(e["v_wn"][m])
            rspd.append(np.full(int(m.sum()), e["ref_speed_mps"]))
        if not uo:
            return None
        ms = _zone_metrics(np.concatenate(uo), np.concatenate(vo), np.concatenate(us),
                           np.concatenate(vs), np.concatenate(rspd))
        mw = _zone_metrics(np.concatenate(uo), np.concatenate(vo), np.concatenate(uw),
                           np.concatenate(vw), np.concatenate(rspd))
        return ms, mw

    point = _eval_subset(ev_rows)
    if point is None:
        return {}
    ms0, mw0 = point
    rng = np.random.default_rng(seed)
    d_spd, d_vec, d_dir = [], [], []
    n_ev = len(ev_rows)
    for _ in range(n_boot):
        idx = rng.integers(0, n_ev, size=n_ev)
        res = _eval_subset([ev_rows[i] for i in idx])
        if res is None:
            continue
        ms_b, mw_b = res
        d_spd.append(ms_b["rmse_speed"] - mw_b["rmse_speed"])
        d_vec.append(ms_b["rmse_vector"] - mw_b["rmse_vector"])
        if math.isfinite(ms_b["mae_dir_deg"]) and math.isfinite(mw_b["mae_dir_deg"]):
            d_dir.append(ms_b["mae_dir_deg"] - mw_b["mae_dir_deg"])

    def _ci(pt: float, samples: list[float]) -> dict:
        if not samples:
            return {"mean": pt, "ci95_low": float("nan"), "ci95_high": float("nan")}
        lo, hi = np.percentile(samples, [2.5, 97.5])
        return {"mean": float(pt), "ci95_low": float(lo), "ci95_high": float(hi)}

    return {
        "n_obs": ms0["n"],
        "surrogate": ms0,
        "windninja": mw0,
        "delta_rmse_speed": _ci(ms0["rmse_speed"] - mw0["rmse_speed"], d_spd),
        "delta_rmse_vector": _ci(ms0["rmse_vector"] - mw0["rmse_vector"], d_vec),
        "delta_mae_dir_deg": _ci(ms0["mae_dir_deg"] - mw0["mae_dir_deg"], d_dir),
    }


# --------------------------------------------------------------------------- plotting
def _hillshade(h: np.ndarray, dx: float) -> np.ndarray:
    gy, gx = np.gradient(h, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = math.radians(135.0), math.radians(45.0)
    return np.clip(math.sin(alt) * np.cos(slope) + math.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0.0, 1.0)


def _plot_pair_figure(pair: dict, dem: np.ndarray, eval_bbox: tuple, map_event: dict | None,
                      solver_title: str, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14.5, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0])

    xmin, ymin, xmax, ymax = eval_bbox
    ext_km = ((xmin - 0.5 * (xmin + xmax)) / 1000.0, (xmax - 0.5 * (xmin + xmax)) / 1000.0,
              (ymin - 0.5 * (ymin + ymax)) / 1000.0, (ymax - 0.5 * (ymin + ymax)) / 1000.0)
    ec, nc = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    dx_dem = (xmax - xmin) / dem.shape[1]
    shade = _hillshade(dem, dx_dem)

    for col, (mtitle, key_u, key_v) in enumerate([
        ("wind_surrogator (3 m AGL)", "u_sur_grid", "v_sur_grid"),
        (f"{solver_title} (3 m AGL)", "u_wn_grid", "v_wn_grid"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(shade, extent=ext_km, cmap="gray", vmin=-0.2, vmax=1.2)
        if map_event is not None and map_event.get(key_u) is not None and map_event[key_u].size > 0:
            ug, vg = map_event[key_u], map_event[key_v]
            sp_ratio = np.hypot(ug, vg) / max(map_event["ref_speed_mps"], 0.5)
            im = ax.imshow(sp_ratio, extent=ext_km, cmap="RdBu_r", vmin=0.2, vmax=1.8, alpha=0.72)
            fig.colorbar(im, ax=ax, shrink=0.78, label="speed / R2 reference speed")
        if map_event is not None:
            sx = (map_event["e"] - ec) / 1000.0
            sy = (map_event["n"] - nc) / 1000.0
            u_m = map_event["u_sur"] if col == 0 else map_event["u_wn"]
            v_m = map_event["v_sur"] if col == 0 else map_event["v_wn"]
            err = np.hypot(u_m - map_event["u_obs"], v_m - map_event["v_obs"])
            sc = ax.scatter(sx, sy, c=err, cmap="inferno", vmin=0.0, vmax=6.0, s=36, edgecolors="k", linewidths=0.6)
            fig.colorbar(sc, ax=ax, shrink=0.78, label="station vector error (m/s)")
            ax.set_title(f"{mtitle}\n{map_event['window_start']} (R2: {map_event['ref_speed_mps']:.1f} m/s "
                         f"from {map_event['ref_dir_deg']:.0f}°)", fontsize=11)
        else:
            ax.set_title(mtitle, fontsize=11)
        ax.set_xlabel("km east of BSB summit")
        ax.set_ylabel("km north of BSB summit")

    zones_order = [z for z in ("all", "windward", "ridgetop", "lee", "plain") if z in pair["zones"]]
    x = np.arange(len(zones_order))
    w = 0.36
    ax_b = fig.add_subplot(gs[1, 0])
    sur_vals = [pair["zones"][z]["surrogate"]["rmse_speed"] for z in zones_order]
    wn_vals = [pair["zones"][z]["windninja"]["rmse_speed"] for z in zones_order]
    ax_b.bar(x - w / 2, sur_vals, w, label="wind_surrogator", color="#1f77b4")
    ax_b.bar(x + w / 2, wn_vals, w, label=solver_title, color="#d95f02")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{z}\n(n={pair['zones'][z]['n_obs']})" for z in zones_order])
    ax_b.set_ylabel("3 m wind speed RMSE (m/s)")
    ax_b.set_title(f"Speed RMSE by topographic zone: wind_surrogator vs {solver_title}")
    ax_b.legend()
    ax_b.grid(axis="y", alpha=0.3)

    ax_d = fig.add_subplot(gs[1, 1])
    means = [pair["zones"][z]["delta_rmse_speed"]["mean"] for z in zones_order]
    lows = [pair["zones"][z]["delta_rmse_speed"]["mean"] - pair["zones"][z]["delta_rmse_speed"]["ci95_low"]
            for z in zones_order]
    highs = [pair["zones"][z]["delta_rmse_speed"]["ci95_high"] - pair["zones"][z]["delta_rmse_speed"]["mean"]
             for z in zones_order]
    ax_d.axhline(0.0, color="k", lw=1.0, ls="--")
    ax_d.errorbar(x, means, yerr=[lows, highs], fmt="o", color="#2ca02c", capsize=5, lw=1.8)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(zones_order)
    ax_d.set_ylabel("ΔRMSE speed (surrogate − WindNinja, m/s)")
    ax_d.set_title("Paired RMSE difference with 95 % bootstrap CI (< 0 favours surrogate)")
    ax_d.grid(alpha=0.3)

    rt = pair["runtime"]
    fig.suptitle(
        f"Big Southern Butte (held-out test site, {pair['n_events']} neutral events): "
        f"wind_surrogator ({rt['surrogate_mean_s']:.2f} s/run) vs {solver_title} "
        f"({rt['windninja_mean_s']:.1f} s/run, {rt['speedup_x']:.1f}× speedup)",
        fontsize=12,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _plot_pareto(summary: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    points = []
    ref_pair = summary.get("surrogate_vs_cfd") or summary.get("surrogate_vs_com")
    if ref_pair:
        points.append((
            "wind_surrogator (GPU)" if not summary.get("surrogate_cpu_mean_s") else "wind_surrogator",
            ref_pair["runtime"]["surrogate_mean_s"],
            ref_pair["zones"]["all"]["surrogate"],
            ref_pair["zones"].get("lee", ref_pair["zones"]["all"])["surrogate"],
            "#1f77b4", "o",
        ))
        if summary.get("surrogate_cpu_mean_s"):
            points.append((
                "wind_surrogator (CPU)",
                summary["surrogate_cpu_mean_s"],
                ref_pair["zones"]["all"]["surrogate"],
                ref_pair["zones"].get("lee", ref_pair["zones"]["all"])["surrogate"],
                "#17becf", "s",
            ))
    if "surrogate_vs_com" in summary:
        p = summary["surrogate_vs_com"]
        points.append((
            "WindNinja-COM",
            p["runtime"]["windninja_mean_s"],
            p["zones"]["all"]["windninja"],
            p["zones"].get("lee", p["zones"]["all"])["windninja"],
            "#ff7f0e", "^",
        ))
    if "surrogate_vs_cfd" in summary:
        p = summary["surrogate_vs_cfd"]
        points.append((
            "WindNinja-CFD (NinjaFOAM)",
            p["runtime"]["windninja_mean_s"],
            p["zones"]["all"]["windninja"],
            p["zones"].get("lee", p["zones"]["all"])["windninja"],
            "#d62728", "D",
        ))

    for ax, idx, title in [(axes[0], 2, "All stations"), (axes[1], 3, "Lee-side stations")]:
        for label, sec, m_all, m_lee, col, mk in points:
            m = m_all if idx == 2 else m_lee
            ax.scatter([max(sec, 1e-2)], [m["rmse_speed"]], color=col, marker=mk, s=95, label=label, zorder=3)
            ax.annotate(label, (max(sec, 1e-2), m["rmse_speed"]), xytext=(6, 6),
                        textcoords="offset points", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("Wall time per 20×20 km simulation (s, log scale)")
        ax.set_ylabel("3 m wind speed RMSE (m/s)")
        ax.set_title(f"Runtime vs error ({title})")
        ax.grid(True, which="both", alpha=0.3)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- report builder
def _load_pred_dir(pred_dir: Path) -> dict[str, dict]:
    out = {}
    if not pred_dir.exists():
        return out
    for p in sorted(pred_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            eid = str(z["event_id"])
            out[eid] = {
                "station_ids": [str(s) for s in z["station_ids"]],
                "u_east": z["u_east"].astype(np.float64),
                "v_north": z["v_north"].astype(np.float64),
                "wall_seconds": float(z["wall_seconds"]),
                "cpu_bench_seconds": float(z["cpu_bench_seconds"]) if "cpu_bench_seconds" in z.files else None,
                "u_grid": z["u_grid"].astype(np.float32) if "u_grid" in z.files else np.empty((0, 0), np.float32),
                "v_grid": z["v_grid"].astype(np.float32) if "v_grid" in z.files else np.empty((0, 0), np.float32),
            }
    return out


def generate_reports(bench_dir: Path, out_dir: Path | None = None,
                     bootstrap_samples: int = 1000, seed: int = 0) -> dict:
    """Build separate pairwise reports and figures: surrogate vs COM and surrogate vs CFD."""
    out_dir = out_dir or (bench_dir / "report")
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(bench_dir / "bsb_master.npz") as z:
        dem_full = z["dem"].astype(np.float32)
        x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
        eval_bbox = tuple(float(v) for v in z["eval_bbox"])
    meta_full = {"x0": x0, "y0": y0, "res": res}
    c0 = max(0, int(round((eval_bbox[0] - x0) / res)))
    r0 = max(0, int(round((y0 - eval_bbox[3]) / res)))
    n_ev_px = int(round((eval_bbox[2] - eval_bbox[0]) / res))
    dem_eval = dem_full[r0:r0 + n_ev_px, c0:c0 + n_ev_px]

    doc = json.loads((bench_dir / "events.json").read_text())
    stn_by_id = {s["plot_id"]: s for s in doc["stations"] if not s.get("is_ref")}
    events_by_id = {e["event_id"]: e for e in doc["events"]}

    sur_preds = _load_pred_dir(bench_dir / "predictions" / "surrogate")
    if not sur_preds:
        raise RuntimeError(f"no surrogate predictions found in {bench_dir / 'predictions' / 'surrogate'}")

    cpu_times = [v["cpu_bench_seconds"] for v in sur_preds.values() if v.get("cpu_bench_seconds")]
    summary: dict = {"surrogate_cpu_mean_s": float(np.mean(cpu_times)) if cpu_times else None}
    csv_rows: list[dict] = []

    for solver, title, key_name, json_name, png_name in [
        ("com", "WindNinja-COM", "surrogate_vs_com", "metrics_vs_com.json", "bsb_surrogate_vs_com.png"),
        ("cfd", "WindNinja-CFD", "surrogate_vs_cfd", "metrics_vs_cfd.json", "bsb_surrogate_vs_cfd.png"),
    ]:
        wn_preds = _load_pred_dir(bench_dir / "predictions" / solver)
        common_ids = sorted(set(events_by_id) & set(sur_preds) & set(wn_preds))
        if not common_ids:
            continue

        rows_by_event = []
        map_event = None
        sur_times, wn_times = [], []
        for eid in common_ids:
            ev = events_by_id[eid]
            sp, wp = sur_preds[eid], wn_preds[eid]
            s_idx = {pid: i for i, pid in enumerate(sp["station_ids"])}
            w_idx = {pid: i for i, pid in enumerate(wp["station_ids"])}
            pids = [pid for pid in sorted(ev["obs"]) if pid in stn_by_id and pid in s_idx and pid in w_idx]
            if not pids:
                continue

            e_arr = np.array([stn_by_id[p]["e"] for p in pids], float)
            n_arr = np.array([stn_by_id[p]["n"] for p in pids], float)
            zones = classify_station_zones(dem_full, meta_full, e_arr, n_arr, ev["ref_dir_deg"])
            u_obs = np.array([ev["obs"][p]["u_east"] for p in pids], float)
            v_obs = np.array([ev["obs"][p]["v_north"] for p in pids], float)
            u_sur = np.array([sp["u_east"][s_idx[p]] for p in pids], float)
            v_sur = np.array([sp["v_north"][s_idx[p]] for p in pids], float)
            u_wn = np.array([wp["u_east"][w_idx[p]] for p in pids], float)
            v_wn = np.array([wp["v_north"][w_idx[p]] for p in pids], float)

            ev_pack = {
                "event_id": eid,
                "window_start": ev["window_start"],
                "ref_speed_mps": float(ev["ref_speed_mps"]),
                "ref_dir_deg": float(ev["ref_dir_deg"]),
                "pids": pids,
                "e": e_arr,
                "n": n_arr,
                "zones": zones,
                "u_obs": u_obs,
                "v_obs": v_obs,
                "u_sur": u_sur,
                "v_sur": v_sur,
                "u_wn": u_wn,
                "v_wn": v_wn,
                "u_sur_grid": sp["u_grid"],
                "v_sur_grid": sp["v_grid"],
                "u_wn_grid": wp["u_grid"],
                "v_wn_grid": wp["v_grid"],
            }
            rows_by_event.append(ev_pack)
            if map_event is None and sp["u_grid"].size > 0 and wp["u_grid"].size > 0:
                map_event = ev_pack
            sur_times.append(sp["wall_seconds"])
            wn_times.append(wp["wall_seconds"])

            spd_o, dir_o = uv_to_speed_dir(u_obs, v_obs)
            spd_s, dir_s = uv_to_speed_dir(u_sur, v_sur)
            spd_w, dir_w = uv_to_speed_dir(u_wn, v_wn)
            for j, pid in enumerate(pids):
                csv_rows.append({
                    "comparison": key_name,
                    "event_id": eid,
                    "window_start": ev["window_start"],
                    "station": pid,
                    "zone": str(zones[j]),
                    "obs_speed_mps": round(float(spd_o[j]), 3),
                    "surrogate_speed_mps": round(float(spd_s[j]), 3),
                    "windninja_speed_mps": round(float(spd_w[j]), 3),
                    "obs_dir_deg": round(float(dir_o[j]), 1),
                    "surrogate_dir_deg": round(float(dir_s[j]), 1),
                    "windninja_dir_deg": round(float(dir_w[j]), 1),
                })

        zone_dict = {}
        for zn in ("all", "windward", "ridgetop", "lee", "plain"):
            zb = _bootstrap_paired_deltas(rows_by_event, zn, bootstrap_samples, seed)
            if zb:
                zone_dict[zn] = zb

        sur_mean = float(np.mean(sur_times))
        wn_mean = float(np.mean(wn_times))
        pair_doc = {
            "solver": solver,
            "solver_title": title,
            "n_events": len(rows_by_event),
            "runtime": {
                "surrogate_mean_s": sur_mean,
                "surrogate_median_s": float(np.median(sur_times)),
                "windninja_mean_s": wn_mean,
                "windninja_median_s": float(np.median(wn_times)),
                "speedup_x": wn_mean / max(sur_mean, 1e-6),
            },
            "zones": zone_dict,
        }
        (out_dir / json_name).write_text(json.dumps(pair_doc, indent=2))
        _plot_pair_figure(pair_doc, dem_eval, eval_bbox, map_event or (rows_by_event[0] if rows_by_event else None),
                          title, out_dir / png_name)
        summary[key_name] = pair_doc

        print(f"\n=== {title} vs wind_surrogator ({len(rows_by_event)} events, "
              f"{pair_doc['runtime']['speedup_x']:.1f}x faster) ===")
        print(f"  {'zone':10s} {'n':>5s}  {'sur_rmse':>8s}  {'wn_rmse':>8s}  {'delta_rmse (95% CI)':>26s}  "
              f"{'sur_bias':>8s}  {'wn_bias':>8s}  {'sur_dir':>7s}  {'wn_dir':>7s}")
        for zn, zd in zone_dict.items():
            d = zd["delta_rmse_speed"]
            print(f"  {zn:10s} {zd['n_obs']:5d}  {zd['surrogate']['rmse_speed']:8.3f}  "
                  f"{zd['windninja']['rmse_speed']:8.3f}  "
                  f"{d['mean']:+7.3f} [{d['ci95_low']:+7.3f}, {d['ci95_high']:+7.3f}]  "
                  f"{zd['surrogate']['bias_speed']:+8.2f}  {zd['windninja']['bias_speed']:+8.2f}  "
                  f"{zd['surrogate']['mae_dir_deg']:7.1f}  {zd['windninja']['mae_dir_deg']:7.1f}")

    if csv_rows:
        with open(out_dir / "station_errors.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    if "surrogate_vs_com" in summary or "surrogate_vs_cfd" in summary:
        _plot_pareto(summary, out_dir / "bsb_pareto_runtime.png")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# --------------------------------------------------------------------------- CLI subcommands
def cmd_fetch(args):
    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)
    if args.cases_jsonl:
        info = check_no_leakage(Path(args.cases_jsonl), min_train_dist_km=args.min_train_dist_km)
        print(f"leakage check passed: nearest train case {info['nearest_train_km']:.1f} km "
              f"({info['n_train']} train cases checked, {info['n_test_near']} held-out BSB test cases)")

    master_npz, wn_tif, eval_bbox = fetch_bsb_terrain(
        cfg, out_dir, half_km=args.half_km, dem_source=args.dem_source, force=args.force
    )
    print(f"terrain ready: {master_npz} and {wn_tif} (bbox {tuple(round(v, 1) for v in eval_bbox)})")

    db_path = Path(args.sqlite) if args.sqlite else download_zenodo_bsb(out_dir, force=args.force)
    stations, events = extract_neutral_events(
        db_path,
        ref_station=args.ref_station,
        eval_bbox=eval_bbox,
        min_ref_speed_mps=args.min_ref_speed,
        max_dir_std_deg=args.max_dir_std,
        n_events=args.n_events,
    )
    events_file = out_dir / "events.json"
    events_file.write_text(json.dumps({"eval_bbox": list(eval_bbox), "stations": stations, "events": events}, indent=2))
    print(f"wrote {len(events)} neutral events across {sum(not s['is_ref'] for s in stations)} target stations "
          f"to {events_file}")


def cmd_run_surrogate(args):
    import torch
    from windsurrogate.dem import MasterDEM
    from windsurrogate.ml.infer import load_model, predict_map
    from windsurrogate.terrain import SmoothedSampler

    out_dir = Path(args.out_dir)
    doc = json.loads((out_dir / "events.json").read_text())
    with np.load(out_dir / "bsb_master.npz") as z:
        dem = MasterDEM(
            data=z["dem"].astype(np.float32),
            x0=float(z["x0"]),
            y0=float(z["y0"]),
            res=float(z["res"]),
            crs=str(z["crs"]),
            logz0=z["logz0"].astype(np.float32),
        )
        eval_bbox = tuple(float(v) for v in z["eval_bbox"])

    ref_stn = next(s for s in doc["stations"] if s["is_ref"])
    targets = [s for s in doc["stations"] if not s["is_ref"]]
    t_ids = np.array([s["plot_id"] for s in targets])
    t_e = np.array([s["e"] for s in targets], float)
    t_n = np.array([s["n"] for s in targets], float)

    model, mcfg, dev = load_model(args.checkpoint, args.device)
    dx = float(mcfg["geometry"]["dx"])
    sampler = SmoothedSampler(dem, cell_sizes=(dx, 2.0 * dx))
    lz_meta = {"x0": dem.x0, "y0": dem.y0, "res": dem.res}
    z0_r2 = float(10.0 ** sample_grid_bilinear(dem.logz0, lz_meta, np.array([ref_stn["e"]]), np.array([ref_stn["n"]]))[0])
    z0_targets = 10.0 ** sample_grid_bilinear(dem.logz0, lz_meta, t_e, t_n)
    f_3m = log_height_factor(10.0, Z_OBS_M, z0_targets)

    # Warm up CUDA kernels once before timing individual events.
    if dev.type == "cuda" and doc["events"]:
        ev0 = doc["events"][0]
        _ = predict_map(model, mcfg, dev, dem, ev0["ref_dir_deg"], uref=10.0, bbox=eval_bbox, sampler=sampler)
        torch.cuda.synchronize()

    cpu_bench_s = None
    if args.bench_cpu_threads > 0 and doc["events"]:
        torch.set_num_threads(args.bench_cpu_threads)
        cpu_model, _, cpu_dev = load_model(args.checkpoint, "cpu")
        ev0 = doc["events"][0]
        t0 = time.perf_counter()
        _ = predict_map(cpu_model, mcfg, cpu_dev, dem, ev0["ref_dir_deg"], uref=10.0, bbox=eval_bbox, sampler=sampler)
        cpu_bench_s = time.perf_counter() - t0
        print(f"CPU single-event benchmark ({args.bench_cpu_threads} threads): {cpu_bench_s:.2f} s", flush=True)

    pred_dir = out_dir / "predictions" / "surrogate"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for k, ev in enumerate(doc["events"]):
        out_npz = pred_dir / f"{ev['event_id']}.npz"
        if out_npz.exists() and not args.force:
            continue
        uref = uref_from_ref_obs(mcfg, ev["ref_speed_mps"], z_obs=Z_OBS_M, z0_ref=z0_r2)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = predict_map(model, mcfg, dev, dem, ev["ref_dir_deg"], uref=uref, bbox=eval_bbox, sampler=sampler)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        grid_meta = {"x0": eval_bbox[0], "y0": eval_bbox[3], "res": dx}
        u10 = sample_grid_bilinear(res["fields"]["u_east"][0], grid_meta, t_e, t_n)
        v10 = sample_grid_bilinear(res["fields"]["v_north"][0], grid_meta, t_e, t_n)
        u3, v3 = u10 * f_3m, v10 * f_3m

        f_map = log_height_factor(10.0, Z_OBS_M, 10.0 ** res["logz0"]) if k == 0 else None
        ug = (res["fields"]["u_east"][0] * f_map).astype(np.float32) if k == 0 else np.empty((0, 0), np.float32)
        vg = (res["fields"]["v_north"][0] * f_map).astype(np.float32) if k == 0 else np.empty((0, 0), np.float32)

        tmp_npz = out_npz.with_suffix(".tmp.npz")
        save_kw = dict(
            event_id=ev["event_id"],
            station_ids=t_ids,
            u_east=u3.astype(np.float32),
            v_north=v3.astype(np.float32),
            wall_seconds=np.float64(wall_s),
            u_grid=ug,
            v_grid=vg,
            grid_bounds=np.asarray(eval_bbox, np.float64),
        )
        if cpu_bench_s is not None:
            save_kw["cpu_bench_seconds"] = np.float64(cpu_bench_s)
        np.savez_compressed(tmp_npz, **save_kw)
        os.replace(tmp_npz, out_npz)
        print(f"surrogate {ev['event_id']} ({ev['window_start']}): {wall_s:.2f} s", flush=True)


def build_apptainer_cmd(rt_bin: str, sif: Path, work_dir: Path) -> list[str]:
    """Build the Apptainer/Singularity command for WindNinja_cli (COM and NinjaFOAM CFD).

    Prefers OpenFOAM 8 (from hpc/windninja.def), then OpenFOAM 2.2.0 (matching WindNinja 3.x
    src/ninjafoam in ekeenan/windninja-momentum), then OpenFOAM 4+. If a sibling `foam_user`
    directory exists next to `sif`, bind-mount it at /foam_user and export it after sourcing
    OpenFOAM's bashrc.
    """
    binds = ["-B", f"{work_dir}:/work"]
    foam_user = sif.parent / "foam_user"
    fu_exports = ""
    if (foam_user / "lib").is_dir() or (foam_user / "bin").is_dir():
        binds += ["-B", f"{foam_user}:/foam_user"]
        fu_exports = (
            'export FOAM_USER_LIBBIN=/foam_user/lib FOAM_USER_APPBIN=/foam_user/bin '
            'LD_LIBRARY_PATH="/foam_user/lib:${LD_LIBRARY_PATH:-}" '
            'PATH="/foam_user/bin:$PATH"; '
        )
    inner = (
        "export FOAM_INST_DIR=/opt/src/OpenFOAM; "
        "for b in /opt/openfoam8/etc/bashrc /opt/src/OpenFOAM/OpenFOAM-2.2.0/etc/bashrc "
        "/opt/src/OpenFOAM/OpenFOAM-*/etc/bashrc /opt/openfoam4/etc/bashrc /opt/openfoam*/etc/bashrc; do "
        'if [ -f "$b" ]; then source "$b" >/dev/null 2>&1 || true; break; fi; done; '
        + fu_exports
        + 'if [ -d /opt/openmpi-4.0.4 ]; then '
        'export PATH="/opt/openmpi-4.0.4/bin:$PATH" '
        'LD_LIBRARY_PATH="/opt/openmpi-4.0.4/lib:${LD_LIBRARY_PATH:-}"; fi; '
        'if [ -d /usr/local/share/windninja ]; then export WINDNINJA_DATA=/usr/local/share/windninja; '
        'elif [ -d /opt/src/windninja/data ]; then export WINDNINJA_DATA=/opt/src/windninja/data; fi; '
        "export OMPI_MCA_btl_vader_single_copy_mechanism=none; "
        "WindNinja_cli /work/run.cfg"
    )
    return [rt_bin, "exec", "--cleanenv", "--no-home", *binds, str(sif), "bash", "-c", inner]


def cmd_run_windninja(args):
    out_dir = Path(args.out_dir).resolve()
    wn_tif = out_dir / "bsb_dem_20km.tif"
    doc = json.loads((out_dir / "events.json").read_text())
    eval_bbox = tuple(float(v) for v in doc["eval_bbox"])
    targets = [s for s in doc["stations"] if not s["is_ref"]]
    t_ids = np.array([s["plot_id"] for s in targets])
    t_e = np.array([s["e"] for s in targets], float)
    t_n = np.array([s["n"] for s in targets], float)

    pred_dir = out_dir / "predictions" / args.solver
    pred_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp"))

    events = [ev for idx, ev in enumerate(doc["events"]) if idx % args.num_shards == args.shard]
    for k, ev in enumerate(events):
        out_npz = pred_dir / f"{ev['event_id']}.npz"
        if out_npz.exists() and not args.force:
            print(f"{args.solver} {ev['event_id']}: exists, skipping", flush=True)
            continue

        with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"wn_{args.solver}_{ev['event_id']}_") as wdir:
            wp = Path(wdir)
            shutil.copy2(wn_tif, wp / "dem.tif")
            out_sub = wp / "out"
            out_sub.mkdir()

            if args.sif:
                sif = Path(args.sif).resolve()
                rt_bin = (
                    shutil.which(args.apptainer_bin)
                    or shutil.which("apptainer")
                    or shutil.which("singularity")
                )
                if not rt_bin:
                    raise RuntimeError("neither apptainer nor singularity found in PATH")
                cfg_txt = format_windninja_cfg(
                    elevation_file=Path("/work/dem.tif"),
                    output_path=Path("/work/out"),
                    speed_mps=ev["ref_speed_mps"],
                    direction_deg=ev["ref_dir_deg"],
                    solver=args.solver,
                    num_threads=args.num_threads,
                    mesh_res_m=args.mesh_res,
                    vegetation=args.vegetation,
                    cfd_iters=args.cfd_iters,
                )
                (wp / "run.cfg").write_text(cfg_txt)
                cmd = build_apptainer_cmd(rt_bin, sif, wp)
            else:
                cfg_txt = format_windninja_cfg(
                    elevation_file=wp / "dem.tif",
                    output_path=out_sub,
                    speed_mps=ev["ref_speed_mps"],
                    direction_deg=ev["ref_dir_deg"],
                    solver=args.solver,
                    num_threads=args.num_threads,
                    mesh_res_m=args.mesh_res,
                    vegetation=args.vegetation,
                    cfd_iters=args.cfd_iters,
                )
                (wp / "run.cfg").write_text(cfg_txt)
                cmd = [args.windninja_bin, str(wp / "run.cfg")]

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=wp, capture_output=True, text=True)
            wall_s = time.perf_counter() - t0
            if proc.returncode != 0:
                tail = (proc.stdout + "\n" + proc.stderr)[-4000:]
                raise RuntimeError(f"WindNinja ({args.solver}) failed on {ev['event_id']}:\n{tail}")

            vel_files = sorted(out_sub.glob("*_vel.asc"))
            ang_files = sorted(out_sub.glob("*_ang.asc"))
            if not vel_files or not ang_files:
                raise RuntimeError(f"WindNinja produced no *_vel.asc/*_ang.asc in {out_sub}")
            spd_g, meta = read_arc_ascii(vel_files[0])
            ang_g, _ = read_arc_ascii(ang_files[0])
            u_grid_raw, v_grid_raw = speed_dir_to_uv(spd_g, ang_g)
            u_pts = sample_grid_bilinear(u_grid_raw, meta, t_e, t_n)
            v_pts = sample_grid_bilinear(v_grid_raw, meta, t_e, t_n)

            keep_map = ev["event_id"] == doc["events"][0]["event_id"]
            ug = _resample_to_bbox(u_grid_raw, meta, eval_bbox, args.mesh_res) if keep_map else np.empty((0, 0), np.float32)
            vg = _resample_to_bbox(v_grid_raw, meta, eval_bbox, args.mesh_res) if keep_map else np.empty((0, 0), np.float32)

        tmp_npz = out_npz.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_npz,
            event_id=ev["event_id"],
            station_ids=t_ids,
            u_east=u_pts.astype(np.float32),
            v_north=v_pts.astype(np.float32),
            wall_seconds=np.float64(wall_s),
            u_grid=ug,
            v_grid=vg,
            grid_bounds=np.asarray(eval_bbox, np.float64),
        )
        os.replace(tmp_npz, out_npz)
        print(f"{args.solver} {ev['event_id']} ({ev['window_start']}): {wall_s:.2f} s", flush=True)


def cmd_report(args):
    out_dir = Path(args.out_dir)
    rep_dir = Path(args.report_dir) if args.report_dir else (out_dir / "report")
    generate_reports(out_dir, rep_dir, bootstrap_samples=args.bootstrap, seed=args.seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", default=None, help="YAML merged over config/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("fetch", help="download Zenodo BSB sqlite + FABDEM/WorldCover terrain on login node")
    p_f.add_argument("--out-dir", required=True)
    p_f.add_argument("--sqlite", default=None, help="existing bsb.sqlite path (otherwise downloaded from Zenodo)")
    p_f.add_argument("--cases-jsonl", default=None, help="verify zero training cases near BSB")
    p_f.add_argument("--min-train-dist-km", type=float, default=20.0)
    p_f.add_argument("--half-km", type=float, default=10.0, help="half width of the 20x20 km evaluation square")
    p_f.add_argument("--dem-source", choices=("fabdem", "copernicus30"), default=None)
    p_f.add_argument("--ref-station", default="R2")
    p_f.add_argument("--min-ref-speed", type=float, default=6.0, help="neutrality threshold at R2 (m/s)")
    p_f.add_argument("--max-dir-std", type=float, default=15.0, help="max 10-min directional std at R2 (deg)")
    p_f.add_argument("--n-events", type=int, default=24)
    p_f.add_argument("--force", action="store_true")
    p_f.set_defaults(func=cmd_fetch)

    p_s = sub.add_parser("run-surrogate", help="predict BSB neutral events with wind_surrogator")
    p_s.add_argument("--out-dir", required=True)
    p_s.add_argument("--checkpoint", required=True)
    p_s.add_argument("--device", default=None)
    p_s.add_argument("--bench-cpu-threads", type=int, default=0, help="if >0, also time one CPU run with N threads")
    p_s.add_argument("--force", action="store_true")
    p_s.set_defaults(func=cmd_run_surrogate)

    p_w = sub.add_parser("run-windninja", help="predict BSB neutral events with WindNinja (com or cfd)")
    p_w.add_argument("--out-dir", required=True)
    p_w.add_argument("--solver", choices=("com", "cfd"), required=True)
    p_w.add_argument("--sif", default=None, help="Apptainer .sif image with WindNinja + NINJAFOAM")
    p_w.add_argument("--apptainer-bin", default="apptainer")
    p_w.add_argument("--windninja-bin", default="WindNinja_cli")
    p_w.add_argument("--num-threads", type=int, default=24)
    p_w.add_argument("--mesh-res", type=float, default=50.0)
    p_w.add_argument("--vegetation", default="grass")
    p_w.add_argument("--cfd-iters", type=int, default=300)
    p_w.add_argument("--shard", type=int, default=0)
    p_w.add_argument("--num-shards", type=int, default=1)
    p_w.add_argument("--force", action="store_true")
    p_w.set_defaults(func=cmd_run_windninja)

    p_r = sub.add_parser("report", help="separate pairwise metrics and figures (vs COM and vs CFD)")
    p_r.add_argument("--out-dir", required=True)
    p_r.add_argument("--report-dir", default=None)
    p_r.add_argument("--bootstrap", type=int, default=1000)
    p_r.add_argument("--seed", type=int, default=0)
    p_r.set_defaults(func=cmd_report)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
