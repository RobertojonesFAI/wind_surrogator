# wind_surrogator

Complete CFD wind surrogate: runs large-scale terrain wind simulations in minutes instead of the hours or days a CFD solver would need.

OpenFOAM is run over thousands of real terrain patches cut from a DEM. A U-Net is trained to reproduce the OpenFOAM wind field, and is then applied tile by tile over DEMs of any size. The outputs (speed-up and compression, flow deflection, recirculation and rotor zones, wind shadow, vertical velocity, turbulence, convergence) are written as georeferenced multi-band GeoTIFFs. They are meant to be used as input layers of a thermal-prediction model.

```
DEM (USGS 3DEP) ─► master DEM in UTM ─► cases (centre, wind direction, z0, spatial split)
   └─► per case: terrain rotated so the wind always blows towards +x, buffer, blend to flat
        └─► terrain-following mesh (one shared topology) ─► simpleFoam (steady RANS k-ε, neutral ABL)
             └─► fields sampled at 10/50/100/200/400 m above ground ─► one .npz per case
                  └─► U-Net (+ transformer bottleneck) ─► tiled inference over large DEMs ─► GeoTIFF
```

## Status

**Worldwide model** (same physics as v1, terrain from every continent, roughness map from land cover) trained on Borah. Over **75,800** worldwide OpenFOAM cases have been simulated on 8 CPU nodes (all 88k terrain crops fetched); the latest frozen training snapshot, **`b3`**, has **73,829** finished cases—61× as many as v1 and 2.1× `b2` (**66,375** train, **3,882** validation, **3,572** test; `74.7 GB` uncompressed `.tar`).

Test split of `b3` (`n = 3,572` held-out terrain blocks never seen in training), 300-epoch `b3` models (`best.pt` / `last.pt`):

| Height above ground | RMSE `u / U_in` (`best` / `last`) | RMSE `w / U_in` (`best` / `last`) | Recirculation IoU (`best` / `last`) | Steady RMSE `u / U_in` (`best` / `last`) |
|---|---|---|---|---|
| 10 m | 0.080 / **0.078** | 0.041 / **0.040** | 0.783 / **0.790** | 0.071 / **0.069** |
| 50 m | 0.068 / **0.068** | 0.029 / **0.028** | 0.753 / **0.758** | 0.059 / **0.059** |
| 100 m | 0.065 / **0.065** | 0.025 / **0.025** | 0.721 / **0.725** | 0.057 / **0.057** |
| 200 m | 0.063 / 0.064 | 0.023 / 0.024 | 0.671 / **0.674** | 0.054 / 0.054 |
| 400 m | **0.061** / 0.064 | **0.022** / 0.023 | **0.591** / 0.588 | **0.051** / 0.055 |

Scaling across frozen snapshots evaluated on the **same 3,572 `b3` test cases** (`3,217` steady + `355` iteration-averaged, 300 epochs each on one L40S GPU):

| Model | Train cases | GPU time | Test loss | Steady loss | Median loss | Skill (all / steady) | `u` 10 m RMSE | Recirc. IoU 10 m |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `b1_e300` (`best.pt`) | 24,598 | ~10 h | 0.0614 | 0.0369 | 0.0080 | 0.954 / 0.964 | 0.087 | 0.765 |
| `b2_e300` (`best.pt`) | 31,645 | ~12.9 h | 0.0577 | 0.0341 | 0.0080 | 0.957 / 0.967 | 0.087 | 0.767 |
| `b2_e300_last` (`last.pt`) | 31,645 | ~12.9 h | 0.0575 | 0.0338 | 0.0068 | 0.957 / 0.967 | 0.084 | 0.773 |
| **`b3_e300` (`best.pt`)** | **66,375** | ~26.7 h | **0.0501** | **0.0290** | 0.0064 | **0.963 / 0.972** | 0.080 | 0.783 |
| `b3_e300_last` (`last.pt`) | **66,375** | ~26.7 h | 0.0804\* | 0.0618\* | **0.0055** | 0.940\* | **0.078** | **0.790** |

Held-out sites and strata on the `b3` test split (`b3_e300` `best.pt` / `last.pt`):

| Held-out region / stratum | n | Skill (`best` / `last`) | `u` 10 m RMSE (`best` / `last`) | Recirc. IoU 10 m (`best` / `last`) |
|---|---:|---|---:|---:|
| Valle de Bravo (Mexico) | 1,071 | 0.985 / **0.987** | 0.049 / **0.045** | 0.805 / **0.821** |
| Tolmin–Kobala (Slovenia) | 7 | 0.983 / **0.986** | 0.058 / **0.051** | 0.801 / **0.819** |
| Owens Valley (USA) | 8 | 0.990 / **0.992** | 0.064 / **0.059** | 0.692 / **0.714** |
| Big Southern Butte (USA, CFD) | 4 | 0.918 / **0.970** | 0.009 / **0.006** | n/a |
| Bir Billing (India) | 545 | **0.956** / 0.955 | 0.105 / **0.104** | 0.773 / **0.779** |
| `global` (random worldwide) | 1,730 | **0.963** / 0.921\* | 0.085 / **0.084** | 0.783 / **0.788** |
| `hard` (top 3 % slope/relief) | 207 | **0.966** / 0.965 | 0.095 / **0.092** | 0.791 / **0.798** |

- **Strong scaling from `b2` to `b3`.** Doubling the training set (`31.6k → 66.4k`) cut overall test loss by **13.2 %** (`0.0577 → 0.0501`), steady-case loss by **15.0 %** (`0.0341 → 0.0290`, **skill 0.972**), and median case loss by **19.1 %** (`0.0068 → 0.0055`), while lifting steady 10 m recirculation IoU to **0.801** (`0.790` all cases).
- **Relief breakdown (`b3_e300` `best` / `last`).** 10 m `u` RMSE drops to **1.5–3.3 %** below 400 m relief (`0.015–0.029` on `last`), **4.4–6.5 %** at 400–1,500 m, **11.1–11.2 %** at 1,500–2,500 m, and **14.3 %** above 2,500 m (`IoU = 0.751`, improved from `0.150 / 0.735` on `b2`).
- **Oscillating cases and `best.pt` vs. `last.pt` (`*`).** The 10 % of test cases (`n = 355`) whose CFD never settled (label = average of iterations 1000–1500) still carry most of the error (`loss 0.242` vs. `0.029` steady on `b3_e300`). In `b3`, extreme-TKE (`k`) outliers in the new training cases cause `last.pt` to overfit `k` on a narrow tail of 1,500–2,500 m test cases (`worst 5 % = 73 %` of error, vs. `56 %` on `best.pt`), even though `last.pt` keeps improving `u`, `w`, recirculation IoU and median loss (`0.0055`). **`b3_e300/best.pt`** is therefore the recommended general-purpose checkpoint.

![Worldwide model scaling from b1 to b3 and relief breakdown](docs/figures/b3_scaling.png)

![Worldwide b3 accuracy across altitude and held-out flying sites](docs/figures/b3_sites_and_heights.png)

Details in [docs/global.md](docs/global.md) (dataset) and [docs/hpc.md](docs/hpc.md) (training on Borah). Figures generated with [tools/make_result_figures.py](tools/make_result_figures.py).

### Field benchmark vs. WindNinja (Big Southern Butte)

First out-of-sample field test against real 3 m surface anemometers on Big Southern Butte, Idaho (~800 m isolated volcanic dome, USFS campaign archive, Zenodo `10.5281/zenodo.8226638`). The site is held out completely from training (nearest training case 26.9 km away across 176,508 cases). Both models run on the same 20 × 20 km UTM 12N domain at 50 m resolution over 24 near-neutral 10-minute events (908 observations across 56 target sensors; flat-plain reference sensor `R2` sets the inflow and is excluded from evaluation).

![Big Southern Butte field benchmark against WindNinja-COM and WindNinja-CFD](docs/figures/bsb_windninja_comparison.png)

First comparison: `wind_surrogator` (`b2`, 300 epochs, `last.pt`, scaled from 10 m to 3 m AGL via local WorldCover `z0`) vs. **WindNinja-COM** (`momentum_flag = false`, `grass`, 24 CPU cores):

| Topographic zone | n | `wind_surrogator` RMSE (m/s) | WindNinja-COM RMSE (m/s) | ΔRMSE (95 % CI) | `wind_surrogator` bias | WindNinja-COM bias | Dir MAE (°) sur / WN |
|---|---:|---:|---:|---|---:|---:|---:|
| **All** | 908 | **4.59** | 5.24 | **−0.65** `[−0.95, −0.39]` | **+1.54** | +2.76 | 67.1 / 66.0 |
| **Lee** | 341 | **4.33** | 5.61 | **−1.29** `[−1.95, −0.69]` | **+0.56** | +3.81 | 74.0 / 69.6 |
| **Ridgetop** | 96 | **6.33** | 7.73 | **−1.40** `[−1.94, −0.90]` | **+2.65** | +3.49 | 95.5 / 100.4 |
| **Windward** | 317 | 4.92 | 4.75 | +0.17 `[−0.14, +0.45]` | +2.21 | +1.90 | 61.3 / 61.7 |
| **Plain** | 154 | 2.84 | 2.90 | −0.06 `[−0.16, +0.04]` | +1.61 | +1.76 | 46.7 / 45.6 |

- **62× faster than WindNinja-COM.** `wind_surrogator` takes **~0.69 s per 20 × 20 km event** on one L40S GPU (`21.2 s` on 8 CPU threads), against **~43 s** for WindNinja-COM on 24 CPU cores.
- **Main gain is on the lee side and crest.** Mass-conserving WindNinja-COM cannot separate flow behind the dome and overpredicts lee-side speeds by `+3.81 m/s`; `wind_surrogator` cuts lee-side bias by 85 % (`+0.56 m/s`) and lee-side RMSE by 23 % (`4.33` vs. `5.61 m/s`). Windward and plain errors are statistically tied.
- **Caveats.** Both models share a ~`+1.6–1.8 m/s` positive bias on the flat plain because picking the strongest 10-minute `R2` windows introduces local-peak selection bias (identical forcing for both models).

Second comparison: the same `wind_surrogator` model (`b2`, 300 epochs, `last.pt`) vs. **WindNinja-CFD** (`momentum_flag = true`, NinjaFOAM steady RANS, 300 iterations, `grass`, 24 CPU cores):

| Topographic zone | n | `wind_surrogator` RMSE (m/s) | WindNinja-CFD RMSE (m/s) | ΔRMSE (95 % CI) | `wind_surrogator` bias | WindNinja-CFD bias | Dir MAE (°) sur / WN |
|---|---:|---:|---:|---|---:|---:|---:|
| **All** | 908 | 4.59 | 4.57 | `+0.02` `[−0.41, +0.45]` | +1.54 | −0.23 | **67.1** / 69.6 |
| **Lee** | 341 | **4.33** | 4.69 | **−0.37** `[−0.75, +0.02]` | **+0.56** | −0.91 | **74.0** / 77.8 |
| **Ridgetop** | 96 | **6.33** | 6.98 | **−0.65** `[−1.52, +0.30]` | +2.65 | −2.01 | 95.5 / 92.4 |
| **Windward** | 317 | 4.92 | **4.27** | `+0.66` `[+0.14, +1.13]` | +2.21 | **+0.67** | **61.3** / 64.8 |
| **Plain** | 154 | 2.85 | **2.57** | `+0.28` `[−0.03, +0.58]` | +1.61 | **+0.52** | **46.7** / 47.9 |

- **160× faster (median) than WindNinja-CFD at matching overall accuracy.** Overall RMSE is statistically tied (`4.59` vs. `4.57 m/s`, `ΔRMSE = +0.02 m/s`, 95 % CI `[−0.41, +0.45]`), while `wind_surrogator` runs in **~0.68 s median** on one L40S GPU against **~109.5 s median** (`195.3 s` mean, **285× mean speedup**) for WindNinja-CFD on 24 CPU cores.
- **Stronger on lee slopes and ridges; higher speed bias on windward slopes.** `wind_surrogator` reduces lee-side RMSE by ~8 % (`4.33` vs. `4.69 m/s`) and ridgetop RMSE by ~9 % (`6.33` vs. `6.98 m/s`) with lower overall direction MAE (`67.1°` vs. `69.6°`), while WindNinja-CFD has near-zero global bias (`−0.23 m/s`) and lower windward error.
- **`b3` check (physics floor confirmed).** Evaluating **`b3_e300_last`** (`66.4k` train cases) on the same 24 field events gives statistically indistinguishable real-sensor error (**4.66 m/s** overall, **4.40 m/s** lee, **6.40 m/s** ridgetop, **67.0°** dir MAE; **0.64 s** median GPU / **14.2 s** on 8 CPU threads → **64×** vs. COM and **172× median / 295× mean** vs. CFD), even though `b3` reaches **0.6 % error** (`0.006`) against OpenFOAM on Big Southern Butte's CFD test cases. Remaining field error is therefore dominated by v1 neutral/uniform-inflow physics rather than training data volume—motivating **v2** (stratified flow) rather than further v1 dataset expansion. Protocol and full `b2`/`b3` tables in [docs/benchmark-windninja.md](docs/benchmark-windninja.md).

### Example maps

The worldwide model (300 epochs on `b2`; `b3` maps follow the same pipeline) over three flying sites, 30 × 30 km around each, for wind from N, E, S and W. Terrain is FABDEM, roughness comes from ESA WorldCover (lakes are smooth, forest is rough). Left: speed-up at 10 m above ground, with reversed flow hatched. Right: zones of reversed flow, coloured by how high above ground they reach. Neutral atmosphere only: no thermals, no stratification. Made with [tools/demo_sites.py](tools/demo_sites.py).

**King Mountain, Idaho, USA**: the deep rotors (200–400 m) sit in the lee of the main ridge when the wind crosses it (E or W). Wind along the ridge (N or S) leaves only small ones in the side gullies.

<img src="docs/examples/king_mountain.png" width="49%"> <img src="docs/examples/king_mountain_rotors.png" width="49%">

**Annecy, France**: the wind speeds up over the smooth lake. Large rotors form behind the ridges when the wind crosses the valley (E or W).

<img src="docs/examples/annecy.png" width="49%"> <img src="docs/examples/annecy_rotors.png" width="49%">

**Valle de Bravo, Mexico**: gentler, forested terrain. Rotors are smaller, the largest in the steeper hills south and south-west of the lake.

<img src="docs/examples/valle_de_bravo.png" width="49%"> <img src="docs/examples/valle_de_bravo_rotors.png" width="49%">

**v1** (neutral atmosphere, 50 m resolution) is trained on 1,217 OpenFOAM cases over two regions of Idaho: Cervidae Peak / Boise Front, and the Lost River Range.

Validation split (terrain blocks never used for training):

| Height above ground | RMSE of u / U_in | Recirculation IoU |
|---|---|---|
| 10 m | 0.092 | 0.64 |
| 50 m | 0.084 | 0.56 |
| 100 m | 0.081 | 0.53 |
| 200 m | 0.074 | 0.46 |
| 400 m | 0.061 | n/a (almost no recirculation) |

- **Skill vs. "flat terrain": 0.93.** The surrogate's mean squared error is 7 % of the error of assuming undisturbed flow.
- **Training:** 120 epochs, about 8 s per epoch on one A100.
- **Inference:** about 1 minute per wind direction for a ~133 × 138 km region at 50 m (A100).
- **Test-split numbers:** produced with `windsurrogate evaluate` (see below).

**Worldwide dataset:** stratified sampling from a global terrain-descriptor grid, FABDEM / Copernicus elevation and ESA WorldCover per location, z0 per ground face in OpenFOAM. See [docs/global.md](docs/global.md).

**v2** (stratified flow: foehn, downslope windstorms, hydraulic jumps, mountain waves, gap winds) is at the design stage; see [docs/v2-stratified-design.md](docs/v2-stratified-design.md).

## Physics and numerics (v1)

| | |
|---|---|
| Solver | OpenFOAM v2412 (openfoam.com, conda-forge build), `simpleFoam`, steady, incompressible, SIMPLEC |
| Turbulence | k-ε with ABL constants (κ = 0.40, σε = 1.11; Hargreaves & Wright 2007). RNG k-ε and k-ω SST selectable |
| Inflow | `atmBoundaryLayerInlet{Velocity,K,Epsilon}`: Richards & Hoxey log profile, Uref = 10 m/s at 100 m |
| Ground | `atmNutkWallFunction` / `atmEpsilonWallFunction` with roughness z0 (0.02–0.5 m, log-uniform per case) |
| Top / sides / outlet | constant shear stress / symmetry / fixed pressure with `inletOutlet` |
| Mesh | terrain-following hexahedra (sigma coordinate), 50 m cells in the core, ×1.15 growth to 300 m, 30 levels, 5 m first cell, ~1.0 M cells. One shared topology: per case only `points` change |
| Domain | 6.4 km labelled core; real terrain over the network input window (4.8 km upwind, 1.6 km sideways and downwind); then 1.5 km cosine blend to flat and 0.5 km flat |
| Convergence | 98 probes in the core (10 and 100 m AGL). A case stops when no probe changes by more than 0.2 % of Uref over 200 iterations. If the flow keeps oscillating (steep lee slopes), the label is the average of iterations 1000–1500 |

**Normalisation.** In neutral RANS over rough ground the flow scales with Uref, so a single speed is simulated. The network predicts u/U_in(z), v/U_in(z), w/U_in(z) and k/k_in, where U_in is the inflow profile at the same height. Wind direction is removed by rotating the terrain, so the network always sees "wind from −x".

**Network.** U-Net (base 48 channels, 4 levels) with a 2-layer transformer at the bottleneck for global context, about 16.7 M parameters.
- Input: 4 channels × 192 × 256 px at 50 m (relative elevation, dh/dx, dh/dy, log10 z0).
- Output: 20 channels × 128 × 128 px (u, v, w, k at 5 heights).
- Augmentation: mirror across the wind axis.

## Quick start

### Google Colab (no local install)

1. Zip this repository as `windsurrogate_code.zip` and upload it to `MyDrive/windsurrogate/`.
2. **`notebooks/01_generate_cfd_dataset.ipynb`** (CPU, High-RAM). Installs OpenFOAM (cached on Drive), downloads the DEMs, samples the cases and runs one shard of them. Open one session per shard to run in parallel.
3. **`notebooks/02_train_unet.ipynb`** (GPU). Copies the dataset to local disk, trains (resumable), then evaluates on the test split.
4. **`notebooks/03_predict_maps.ipynb`** (GPU). One GeoTIFF per wind direction over each region's DEM.

Practical notes, including what to do when Drive disconnects, are in [docs/colab-guide.md](docs/colab-guide.md).

### Command line

```bash
micromamba create -f environment.yml && micromamba activate foam   # OpenFOAM + Python deps
pip install -e ".[ml]"                                              # + PyTorch for train / evaluate / predict

windsurrogate --config my.yaml prepare                       # DEMs + cases.jsonl
windsurrogate --config my.yaml run --shard 0 --num-shards 2 --hours 11
windsurrogate --config my.yaml status
windsurrogate --config my.yaml train
windsurrogate --config my.yaml evaluate --checkpoint runs/idaho/checkpoints/best.pt --split test
windsurrogate predict --checkpoint best.pt --dem dem/lost_river.tif --out wind_270.tif --theta 270 --z0 0.1
```

Worldwide dataset ([docs/global.md](docs/global.md)):

```bash
G="windsurrogate --config config/global.yaml --set project_dir=runs/global"
$G global-descriptors          # terrain statistics on a ~10 km world grid (GLO-90)
$G global-sample               # stratified locations + case queue (pilot first)
$G global-fetch                # elevation + land-cover crop per location
$G run --shard 0 --num-shards 8
$G status --by stratum --failures 10
```

Any setting can be overridden with `--set`, for example `--set geometry.dx=60 --set sampling.n_cases=1500`.

### Clusters and VMs

- `hpc/setup_env.sh` installs the environment.
- `hpc/run_cfd.slurm` runs one shard per node as a Slurm job array, one case per physical core.
- `hpc/run_vm.sh` does the same on a single cloud VM.
- `hpc/snapshot_dataset.sh` and `hpc/train_gpu.slurm` freeze the finished cases and train on one GPU node.

Details in [docs/hpc.md](docs/hpc.md).

## Outputs

`predict` writes one GeoTIFF per wind direction and z0. Bands are named `<field>_<height>m`:

| Field | Meaning |
|---|---|
| `u_east`, `v_north`, `w` | wind components (m/s) |
| `tke` | turbulent kinetic energy (m²/s²) |
| `speed`, `speedup` | horizontal speed and speed / inflow speed at that height (> 1 compression, < 0.6 shadow) |
| `dir_from`, `deflection` | wind direction and turning relative to the inflow (degrees, + = to the left) |
| `ti` | turbulence intensity |
| `convergence` | −∇ₕ·U (1/s) |
| `recirculation` | along-wind component < 0: rotor or separated flow |
| `shadow`, `compression` | masks from the speed-up thresholds |
| `terrain_m` | terrain elevation |

Everything scales with the reference wind (U ∝ Uref, k ∝ Uref²). In practice it is enough to precompute 12–16 directions and interpolate between the two nearest ones.

`evaluate` writes, to `<checkpoint dir>/eval_<split>/`:
- `metrics_<split>.json`: aggregate metrics, also broken down by region and by terrain relief;
- `cases_<split>.csv`: one row per case;
- `figures/`: CFD vs. surrogate side by side (speed-up, w, recirculation), spread across the best, median and worst cases.

## Repository layout

```
config/default.yaml          all settings (regions, DEM, geometry, flow, solver, sampling, training)
windsurrogate/dem.py         3DEP / Copernicus download, mosaic, reprojection, synthetic test DEM
windsurrogate/geometry.py    fixed case geometry (windows, nodes, grading)
windsurrogate/terrain.py     rotated terrain with anti-aliasing, blend to flat, sigma mesh
windsurrogate/sampling.py    case sampling and spatial block split (no train/test leakage)
windsurrogate/foamcase.py    OpenFOAM case writer and shared topology
windsurrogate/runner.py      resumable, shardable worker; probe-based convergence stop
windsurrogate/postprocess.py sampling at fixed heights above ground -> .npz
windsurrogate/derived.py     derived fields for the thermal model
windsurrogate/ml/            dataset, U-Net, training, evaluation, tiled inference -> GeoTIFF
notebooks/                   Colab notebooks (generated by tools/make_notebooks.py)
tools/demo_sites.py          example wind and rotor maps over flying sites (docs/examples/)
tools/benchmark_windninja.py Big Southern Butte benchmark against WindNinja (COM and CFD)
tools/make_result_figures.py summary figures for scaling and field benchmarks (docs/figures/)
hpc/                         environment setup, Slurm array job, single-VM runner
tests/                       unit tests (pytest) and a manual physics check (needs OpenFOAM)
docs/                        design notes, operations guides, v2 design
```

## Tests

```bash
pytest tests/                                   # inference geometry oracle + evaluation smoke test
python tests/physics_check.py my.yaml           # flat-terrain and Gaussian-hill checks (needs OpenFOAM, a few minutes)
```

Physics checks done so far:
- **Flat terrain:** the inflow log profile is kept to the outlet within 2.8 % below 500 m.
- **Gaussian hill** (H = 300 m, σ = 600 m): crest speed-up of 1.62 at 10 m, decreasing to 1.14 at 400 m; lee wake of 0.45·U_in at 10 m.
- **Inference oracle:** rotation, tiling, blending and vector rotation are consistent for any direction, and chunked prediction equals single-pass prediction.

## Cost

- One case takes 20–80 minutes on one core (300–1,500 iterations), about 1.0–1.5 cases per core-hour. It uses ~1.3 GB of RAM and writes ~1.4 MB.
- A Colab CPU High-RAM session (8 vCPU = 4 physical cores) runs 4 cases at a time, about 5–7 cases per hour, at about 0.5 compute units per hour.
- Training is cheap; most of the budget goes to the CFD.

## Known limitations (v1)

- **Neutral, steady atmosphere.** v1 captures the mechanical effects: crest compression, channelling, deflection, shadow, lee separation. It does not capture thermally driven slope and valley winds, or anything that needs stratification: mountain waves and wave rotors, foehn, downslope windstorms, hydraulic jumps, blocking. That is the goal of v2.
- k-ε tends to underestimate recirculation length on steep slopes; k-ω SST can be compared on a subset.
- z0 is uniform per case in v1. The worldwide cases use a z0 map from land cover.
- v1 is trained on Idaho terrain only; the worldwide model covers every continent.
- Steady RANS has no steady solution behind the steepest slopes; there the label is an iteration average, and those cases carry most of the surrogate's error.

## Roadmap

### User-friendly WindNinja-style UI application

The longer-term product goal is to package the trained surrogate solver into a standalone, user-friendly graphical application modeled on WindNinja, so pilots, forecasters and analysts can run CFD-grade terrain wind simulations without touching Python, OpenFOAM or the command line:

- **Interactive domain selection:** pick any area on a map and fetch elevation (DEM) and land-cover roughness automatically, or load a custom GeoTIFF DEM.
- **Simple wind setup:** specify domain-average wind speed and direction (or pull forcing from weather models) and select output heights above ground.
- **Bundled solver (GPU or CPU):** run the trained surrogate locally in seconds (sub-second on GPU) with no external CFD installation.
- **Interactive visualisation & export:** inspect wind vectors, speed-up, vertical velocity (`w`), turbulence (`tke`) and rotor/recirculation zones directly in the app, and export standard GIS outputs (GeoTIFF, KMZ/KML, ASCII grids).

### Physics and model roadmap

- Continue scaling the worldwide neutral model and evaluating against field benchmarks (Big Southern Butte vs. WindNinja-COM and WindNinja-CFD, plus additional mountain-ridge sites).
- Build **v2** for thermally stratified flows (mountain waves, foehn, downslope windstorms, blocking); see [docs/v2-stratified-design.md](docs/v2-stratified-design.md).

## Documentation

- [docs/design-v1.md](docs/design-v1.md): v1 decisions, validation and results
- [docs/colab-guide.md](docs/colab-guide.md): running on Google Colab
- [docs/hpc.md](docs/hpc.md): Slurm clusters and cloud VMs
- [docs/benchmark-windninja.md](docs/benchmark-windninja.md): Big Southern Butte benchmark against WindNinja
- [docs/v2-stratified-design.md](docs/v2-stratified-design.md): v2 design (stratified flow)
