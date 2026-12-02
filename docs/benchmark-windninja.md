# Benchmark against WindNinja at Big Southern Butte

Compares `wind_surrogator` on Borah against **both** solvers of [WindNinja](https://github.com/firelab/windninja), reported as two separate head-to-head evaluations:

1. **`wind_surrogator` vs. `WindNinja-COM`** (`momentum_flag = false`, diagnostic conservation of mass).
2. **`wind_surrogator` vs. `WindNinja-CFD`** (`momentum_flag = true`, NinjaFOAM steady incompressible RANS `simpleFoam` with RNG $k\text{-}\epsilon$).

## Why Big Southern Butte

- **Zero training leakage.** `big_southern_butte` (`43.396°N, 113.022°W`) is held out in the `test` split of `config/sites.yaml` (`radius_km: 12` plus `split_buffer_km: 12` = 24 km radius with no training cases).
- **Canonical WindNinja validation site.** An isolated ~800 m volcanic dome on the Eastern Snake River Plain instrumented with >50 3-m cup-and-vane anemometers (Butler et al., 2015; Forthofer et al., 2014; Wagenbrenner et al., 2016, 2019). Public archive: Zenodo DOI [`10.5281/zenodo.8226638`](https://doi.org/10.5281/zenodo.8226638) (`bsb.zip` → `bsb.sqlite`).
- **Right scale for a 50 m mesh.** A 20 × 20 km evaluation square in UTM Zone 12N (`EPSG:32612`) at 50 m resolution matches the $19 \times 20\text{ km}$ domain of Wagenbrenner et al. (2019, Table 3).

## Experimental protocol

- **Observations (`bsb.sqlite`):** 30-s records (`Quality = 'OK'`, campaign dataloggers `bsb_%`, speeds converted from mph to m/s with `0.44704`) are vector-averaged over 10-minute windows.
- **Near-neutral event selection:** windows where the flat-plain upwind reference station `R2` (~5 km SW of the butte, 3 m AGL) has $U_{R2} \ge 6.0\text{ m/s}$ and directional standard deviation $\sigma_\theta \le 15^\circ$, spaced at least 2 hours apart and stratified round-robin across 8 compass sectors ($N = 24$ events by default).
- **No free parameters, no `R2` target leakage:** `R2` sets the inflow $(U_{R2}, \theta_{R2})$ at 3 m AGL for all models and is excluded from the evaluated stations:
  - `WindNinja_cli` runs on the exact 20 × 20 km GeoTIFF (`bsb_dem_20km.tif`) with `domainAverageInitialization`, `input_speed = U_R2`, `input_wind_height = 3.0 m`, `output_wind_height = 3.0 m`, `vegetation = grass`, `mesh_resolution = 50.0 m`.
  - `wind_surrogator` runs `predict_map()` over the same 20 × 20 km `bbox` (with its standard upwind FABDEM + WorldCover context), scales `uref` from $(U_{R2}, z_{0,R2})$ via `inflow_profile`, and brings its 10 m prediction to 3 m AGL with the local neutral log profile $\ln((3 + z_0)/z_0)/\ln((10 + z_0)/z_0)$.
- **Separate reports (`report/`):** `metrics_vs_com.json` + `bsb_surrogate_vs_com.png` and `metrics_vs_cfd.json` + `bsb_surrogate_vs_cfd.png`, broken down dynamically per wind direction into `all`, `windward`, `ridgetop`, `lee` and `plain`, with 95 % bootstrap confidence intervals over events on $\Delta\text{RMSE}$, plus `bsb_pareto_runtime.png`.

## Running on Borah

### 1. Obtain the WindNinja + NinjaFOAM container (once)

The `conda-forge` `windninja` package builds with `-DNINJAFOAM=False` (no CFD solver). On Borah, where `--fakeroot` is disabled, pull a prebuilt momentum image via `apptainer pull` on `-p short` (no root required):

```bash
export PROJECT=/bsuscratch/$USER/windsurrogate/global
module load apptainer/1.2.5
export DOCKER_URI=docker://ekeenan/windninja-momentum:latest
sbatch -p short -J pull_wn -c 4 --mem=16G -t 00:45:00 \
  -o logs/pull_wn_%j.out --wrap="bash hpc/setup_windninja.sh"
```

*(On systems with `--fakeroot`, running `bash hpc/setup_windninja.sh` without `DOCKER_URI` builds `hpc/windninja.def` directly from upstream `firelab/windninja`.)*

### 2. Fetch terrain and Zenodo observations (login node)

```bash
export PROJECT=/bsuscratch/$USER/windsurrogate/global
python tools/benchmark_windninja.py --config config/global.yaml fetch \
  --out-dir "$PROJECT/bench_bsb" \
  --cases-jsonl "$PROJECT/cases.jsonl"
```

### 3. Run the three models on compute nodes

Use `-p short` for the CPU jobs so they do not contend with the `cpu=384` QOS cap of `bsudfq` while CFD dataset jobs are running:

```bash
mkdir -p logs

# wind_surrogator on one L40S GPU (also times one 8-thread CPU run for the Pareto plot)
MODE=surrogate PROJECT=$PROJECT RUN=b2_e300_last BENCH_CPU_THREADS=8 \
  sbatch -p gpu-l40 --gres=gpu:L40:1 -c 8 --mem=32G -t 00:30:00 hpc/benchmark_windninja.slurm

# WindNinja-COM (momentum_flag = false), all 24 events on one 24-core node (~5-10 min)
MODE=com PROJECT=$PROJECT \
  sbatch -p short -c 24 --mem=64G -t 01:00:00 hpc/benchmark_windninja.slurm

# WindNinja-CFD (momentum_flag = true, 300 iterations), 6-task array (4 events per node)
MODE=cfd NUM_SHARDS=6 PROJECT=$PROJECT \
  sbatch -p short --array=0-5 -c 24 --mem=96G -t 06:00:00 hpc/benchmark_windninja.slurm
```

Each run writes one `.npz` per event under `$PROJECT/bench_bsb/predictions/{surrogate,com,cfd}/` and skips finished events if resubmitted.

### 4. Generate separate reports and figures

`report` can be run as soon as `surrogate` + `com` finish, and re-run once `cfd` finishes:

```bash
python tools/benchmark_windninja.py report --out-dir "$PROJECT/bench_bsb"
```

Outputs in `$PROJECT/bench_bsb/report/`:
- `metrics_vs_com.json` and `bsb_surrogate_vs_com.png` (`wind_surrogator` vs. `WindNinja-COM`)
- `metrics_vs_cfd.json` and `bsb_surrogate_vs_cfd.png` (`wind_surrogator` vs. `WindNinja-CFD`)
- `bsb_pareto_runtime.png` (wall-clock runtime vs. RMSE on all stations and lee-side stations)
- `station_errors.csv` and `summary.json`

## Results

Evaluated on Borah over **24 stratified near-neutral 10-minute events** (`908` observations across `56` 3-m campaign sensors; `R2` excluded as inflow reference; nearest training case `26.9 km` away across `176,508` training cases) on the common 20 × 20 km UTM 12N domain at 50 m resolution.

### Comparison A: `wind_surrogator` (`b2_e300_last`) vs. `WindNinja-COM` (`momentum_flag = false`)

| Zone | n | `wind_surrogator` RMSE (m/s) | WindNinja-COM RMSE (m/s) | ΔRMSE (95 % CI) | `wind_surrogator` bias (m/s) | WindNinja-COM bias (m/s) | Speed-up RMSE (sur / WN) | Dir MAE (°) (sur / WN) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **All** | 908 | **4.592** | 5.242 | **−0.650** `[−0.951, −0.388]` | **+1.54** | +2.76 | **0.488** / 0.548 | 67.1 / 66.0 |
| **Lee** | 341 | **4.325** | 5.614 | **−1.288** `[−1.945, −0.694]` | **+0.56** | +3.81 | **0.448** / 0.576 | 74.0 / 69.6 |
| **Ridgetop** | 96 | **6.328** | 7.732 | **−1.404** `[−1.942, −0.895]` | **+2.65** | +3.49 | **0.658** / 0.791 | **95.5** / 100.4 |
| **Windward** | 317 | 4.921 | 4.754 | +0.167 `[−0.144, +0.453]` | +2.21 | +1.90 | 0.535 / 0.516 | 61.3 / 61.7 |
| **Plain** | 154 | 2.845 | 2.901 | −0.056 `[−0.162, +0.043]` | +1.61 | +1.76 | 0.313 / 0.316 | 46.7 / 45.6 |

- **Wall time per 20 × 20 km run:** `wind_surrogator` = **~0.69 s** on one L40S GPU (**62.2× faster**; `21.22 s` on 8 CPU threads) vs. `WindNinja-COM` = **~43 s** on 24 CPU cores.
- **Interpretation:** WindNinja's conservation-of-mass solver cannot model flow separation in the wake of Big Southern Butte, producing a `+3.81 m/s` speed overprediction on lee slopes. `wind_surrogator` reduces lee-side bias by 85 % (`+0.56 m/s`) and lee-side RMSE by 23 %, and also improves ridgetop speed RMSE by `1.40 m/s`, while matching WindNinja-COM on windward slopes and the surrounding plain. Both models share a ~`+1.6–1.8 m/s` positive bias on the flat plain from selecting the strongest 10-minute `R2` windows.

### Comparison B: `wind_surrogator` vs. `WindNinja-CFD` (`momentum_flag = true`, NinjaFOAM)

Pending execution on Borah (will be added separately once the 24 NinjaFOAM cases complete).
