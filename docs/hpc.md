# Clusters and cloud VMs

The CFD cases are independent serial jobs, so the dataset scales almost linearly with the number of cores.

## Environment

```bash
bash hpc/setup_env.sh                                   # micromamba + env "foam" in $HOME/mamba
MAMBA_ROOT_PREFIX=/scratch/$USER/mamba bash hpc/setup_env.sh   # if $HOME quota is small
```

The env contains OpenFOAM v2412 (conda-forge) and the Python packages for the CFD side. Training needs PyTorch and a GPU; it is usually simpler on Colab or on a GPU node: `pip install -e ".[ml]"`.

## Slurm job array

```bash
cd wind_surrogator
mkdir -p logs
PROJECT=/scratch/$USER/windsurrogate_runs/idaho NUM_SHARDS=8 \
  sbatch -p <partition> --array=0-7 hpc/run_cfd.slurm
```

- **One array task is one shard on one whole node.** It runs one case per physical core; hyper-threading is detected and not used.
- **Copy the project first.** `PROJECT` must contain the same `cases.jsonl` and `dem/` as the main project, plus `dataset/` if you want already-finished cases skipped.
- **Stop time.** `STOP_HOURS` defaults to the job's remaining time minus 2 hours, so no new case starts too close to the time limit.
- **Resources per task.** The script asks for `-c 48 --mem=170G`; override `-c` on nodes with a different core count. Some partitions do not allow `--exclusive`, so the script does not use it.
- **Resubmitting.** Submitting again with the same `NUM_SHARDS` continues where it stopped.
- **Preemptible partitions.** Add `--requeue`. A preempted task only loses the cases that were running.
- **Limits.** Check per-user node limits and maximum wall time:

  ```bash
  scontrol show partition | grep -E "PartitionName|MaxNodes|MaxTime"
  sacctmgr show qos format=Name,MaxTRESPU%30,MaxJobsPU,MaxWall
  ```
- **Default wall time.** Always set the time limit explicitly (`-t`); some clusters default to a few hours.

### Cases per node and core pinning

Many serial OpenFOAM runs on one node compete for memory bandwidth. On two-socket nodes the
kernel's automatic NUMA balancing also keeps migrating their memory between sockets. On
Intel Xeon Gold 6252 nodes (2 × 24 cores), 48 unpinned cases ran at ~18 s per iteration
each, about 4× slower than a case alone, with ~20 % of the CPU time spent in the kernel.

The worker therefore pins each case to one physical core and binds its memory to that
core's socket (`solver.pin_cores`, on by default in `hpc/cluster.yaml`; it uses `numactl`
if available, else `taskset`).

Before a large run, measure the best number of cases per node on the actual hardware:

```bash
srun -p short -N1 -c 48 --mem=170G -t 01:00:00 --pty bash      # interactive session on one node
python -m windsurrogate --config hpc/cluster.yaml --set project_dir=$PROJECT \
  bench --copies 1,24,48 --iters 30 --modes pin,nopin
```

The line to look at is `node: … iter/min` (total iterations per minute for the node). Then
submit with that number of cases per node, e.g. `CONCURRENT=24 sbatch …`, and a time
limit long enough for the slowest cases (up to 1,500 iterations).

### Sizing

At about 1.0–1.5 cases per core-hour with the v1 mesh (measured with 4 cases on 4 cores; with 48 unpinned cases per node it was ~4× lower, so check `bench` first):

| Nodes × cores | Days | Core-hours | Cases (about 80 % efficiency) |
|---|---|---|---|
| 1 × 48 | 1 | 1,150 | ~900–1,400 |
| 8 × 48 | 7 | 64,500 | ~50,000–80,000 |
| 8 × 48 | 14 | 129,000 | ~100,000–160,000 |

The efficiency factor covers queue gaps, cases cut by the time limit, and cases that run to 1,500 iterations.

Each case writes ~1.4 MB, so 100,000 cases need ~140 GB. Running cases also need ~0.3 GB of scratch each, preferably on node-local disk.

More cases of the same two regions add little once the terrain is well covered. A large allocation is better spent on new terrain (the worldwide dataset, [global.md](global.md)) or on the stratified v2 ([v2-stratified-design.md](v2-stratified-design.md)).

## Training on a GPU node

Training uses one GPU, so it needs one node. It reads a frozen snapshot of the dataset, so
it can run while the CFD jobs keep adding cases, and a resumed run sees the same files.

```bash
bash hpc/setup_ml_env.sh                                        # once, on a compute node: env "ml"
PROJECT=$PROJECT TAG=b1 sbatch -p short hpc/snapshot_dataset.sh  # $PROJECT/snapshots/b1/*.tar
PROJECT=$PROJECT SNAPSHOT=b1 EXTRA_CONFIG=config/global.yaml \
  sbatch -p gpu -t 2-00:00:00 hpc/train_gpu.slurm                # checkpoints/b1/last.pt, best.pt
```

- **Installing the env.** Run `setup_ml_env.sh` on a compute node with internet (Borah:
  `dev-session`), not on the login node, which may have a newer glibc than the compute nodes.
- **Driver.** Check the driver on a GPU node first:
  `srun -p <gpu partition> --gres=gpu:1 -t 00:05:00 nvidia-smi`. Its "CUDA Version" must be
  at least the `CUDA` that `setup_ml_env.sh` prints at the end.
- **Partitions.** Check the GPU partitions and their time limits with
  `sinfo -o "%P %G %l %D"`. A GPU type can be requested with `--gres=gpu:<type>:1`. On Borah
  use the L40S nodes (`-p gpu-l40 --gres=gpu:L40:1`): the newest GPUs there, 48 GB each.
  PyTorch builds for CUDA 13 no longer support the older P100 and V100.
- **Time limit.** A checkpoint is written every epoch. Submit the same command again to
  resume, or chain it with `--dependency=afterany:<jobid>`.
- **Snapshot, then training.** Chain the two, so training starts only once the snapshot is
  complete (started earlier, it stops with "no finished snapshot"):

  ```bash
  SNAP=$(PROJECT=$PROJECT TAG=b2 sbatch --parsable -p short hpc/snapshot_dataset.sh)
  PROJECT=$PROJECT SNAPSHOT=b2 EXTRA_CONFIG=config/global.yaml \
    sbatch -p gpu -t 1-00:00:00 -d afterok:$SNAP hpc/train_gpu.slurm
  ```

  Submit each snapshot once: a second job with the same `TAG` stops instead of writing the
  same files. A snapshot only holds the cases finished when it was made; for newer cases,
  make a new one with a new `TAG`.
- **Epochs and scaling.** `EPOCHS` defaults to 100, enough to compare snapshots; train final
  models longer (`EPOCHS=300 RUN=<tag>_e300`). Earlier 100- vs. 300-epoch checks on `b1`/`b2`
  (evaluated on `b2`'s 1,724 test cases) showed 300 epochs cut 10 m `u` RMSE by 9–10 %
  (`0.096 → 0.087` on `b1`, `0.092 → 0.083` on `b2`) even while validation loss barely moved.
  Measured on one NVIDIA L40S and evaluated on the common **`b3` test split** (**3,572** test
  cases: 3,217 steady + 355 iteration-averaged, unseen by every model):

  | Snapshot | Train cases | Checkpoint (300 ep.) | GPU time | Test loss | Steady loss | Median loss | RMSE `u` 10 m | RMSE `k` 10 m | Recirc. IoU 10 m |
  |---|---:|---|---:|---:|---:|---:|---:|---:|---:|
  | `b1` | 24,598 | `b1_e300` (`best.pt`) | ~10 h | 0.0614 | 0.0369 | 0.0080 | 0.087 | 0.283 | 0.765 |
  | `b2` | 31,645 | `b2_e300` (`best.pt`) | ~12.9 h | 0.0577 | 0.0341 | 0.0080 | 0.087 | 0.276 | 0.767 |
  | `b2` | 31,645 | `b2_e300_last` (`last.pt`) | ~12.9 h | 0.0575 | 0.0338 | 0.0068 | 0.084 | 0.275 | 0.773 |
  | **`b3`** | **66,375** | **`b3_e300` (`best.pt`)** | **~26.7 h** | **0.0501** | **0.0290** | 0.0064 | 0.080 | **0.260** | 0.783 |
  | `b3` | **66,375** | `b3_e300_last` (`last.pt`) | ~26.7 h | 0.0804\* | 0.0618\* | **0.0055** | **0.078** | 0.340\* | **0.790** |

  - **Sizing `b3` on L40S:** `b3` (`73,829` samples: `67 GB` train + `4.0 GB` val + `3.7 GB`
    test = `74.7 GB`) unpacks to `/tmp` in ~5 min (requires `≥ 80 GB` free in `$TMPDIR`), runs
    at ~`319–320 s/epoch` (~`26.7 h` for 300 epochs), and needs `-t 2-00:00:00` (exceeding the
    script's 1-day default).
  - **`best.pt` vs. `last.pt` (`*`):** On `b2`, `last.pt` improved `u`, `w` and recirculation
    everywhere without hurting `k`. On `b3`, `last.pt` still improves `u` (`0.078` all / `0.069`
    steady), recirculation IoU (`0.790` all / `0.801` steady) and median case loss (`0.0055`),
    but extreme-TKE (`k`) outliers in the `b3` training set cause `last.pt` to overfit `k` on a
    small tail of 1,500–2,500 m test cases (`worst 5 % = 73 %` of error, vs. `56 %` on
    `best.pt`). Use **`b3_e300/best.pt`** as the balanced default checkpoint; filter or clip
    extreme-`k` training outliers before training wider or future models.
  - To evaluate the last epoch, copy `last.pt` as `best.pt` into a folder of its own under
    `checkpoints/` once training has ended, and name that folder in `RUNS`. Compare models on a
    common test split, not with the validation loss:

  ```bash
  PROJECT=$PROJECT SNAPSHOT=b3 RUNS="b1_e300 b2_e300 b2_e300_last b3_e300 b3_e300_last" \
    EXTRA_CONFIG=config/global.yaml sbatch -p gpu-l40 --gres=gpu:L40:1 hpc/evaluate_gpu.slurm
  ```

  Use the newest snapshot: its test split contains the older snapshots' test cases.
  Steep terrain remains the hardest regime: on `b3_e300`, 10 m `u` RMSE is `1.5–3.3 %` below
  400 m of relief, `4.4–6.5 %` at 400–1,500 m, `11.1–11.2 %` at 1,500–2,500 m, and `14.3 %`
  above 2,500 m (`recirc IoU = 0.751`).

  ![Worldwide model scaling from b1 to b3 and relief breakdown](figures/b3_scaling.png)

  ![Worldwide b3 accuracy across altitude and held-out flying sites](figures/b3_sites_and_heights.png)
- **Backup / Colab.** The snapshot `.tar` files are the copy for Google Drive
  (`rclone copy $PROJECT/snapshots/b1 gdrive:windsurrogate/global/snapshots/b1 -P`). On
  Colab, copy them to local disk and extract them there instead of copying single files.

## Single VM (e.g. a cloud VM)

```bash
bash hpc/setup_env.sh
PROJECT=$HOME/runs/idaho bash hpc/run_vm.sh          # prepare if needed, then run detached
tail -f ~/windcfd.log
bash hpc/run_vm.sh status
```

- **Spot / preemptible VMs** work well: if the VM is stopped, start it again and re-run `run_vm.sh`.
- **Moving results:** copy the `.npz` files back to the main dataset folder, for example through a storage bucket. Copy only files that do not already exist there, so no finished case is overwritten.
