# One model for many MedMNIST datasets

`jointmnist.py` is the script as run for the main models. `jointmnist_v2.py` is the same script with four added options (`--wd`, `--aug`, `--dstop`, `--only`); with those options off it trains the same models. Both are single files with no dependencies beyond `requirements.txt`.

## Design

- **Trunk.** One ResNet-50 with bottleneck stages [3, 4, 6, 3]. 2D inputs use the torchvision layout at 224 × 224; 3D inputs use a 3 × 3 × 3 stride-1 stem on the 28³ volume.
- **Per-dataset parameters.** One linear head and one set of batch-normalization parameters per dataset. The four organ datasets share one head.
- **2D and 3D in one trunk (`j18`).** Each convolution stores one 2D kernel. Images use it as a 2D convolution; volumes use the same weights as ACS convolutions (the kernel split across the three planes).
- **Teacher.** An exponential moving average (momentum 0.9) of the trunk, heads and normalization parameters, evaluated next to the student.
- **Rounds.** Each dataset contributes `min(max(ceil(N/b), umin), umax)` batches per round, in `cyclic` order (one dataset after another) or `mixed` order (shuffled).
- **Selection.** The round with the best mean validation AUC over the model's datasets is tested, so one checkpoint serves every dataset.

## Models (`--model`)

| Flag | Model |
|---|---|
| `j12` | (i) one 2D ResNet-50 on the 12 MedMNIST2D datasets |
| `j6` | (ii) one 3D ResNet-50 on the 6 MedMNIST3D datasets |
| `j6_acs` | control: the six 3D datasets with ACS convolutions |
| `j18` | (iii) one trunk for all 18, tied 2D/ACS weights |
| `j18_untied` | control: as `j18` with separate 2D and 3D trunk weights |

## Main options

| Option | Meaning | Value used |
|---|---|---|
| `--schedule` | `cyclic` or `mixed` order within a round | `mixed` (cyclic as ablation) |
| `--rounds` | number of rounds; learning rate ×0.1 at 50% and 75% | 100 |
| `--umin`, `--umax` | batches per dataset per round; `--umax 0` = full epoch | 20, 150 (2D and all-18); `--umax 0` (3D only) |
| `--lr`, `--bs2d`, `--bs3d` | Adam learning rate and batch sizes, as in the authors' code | 0.001, 128, 32 |
| `--ema` | teacher momentum | 0.9 |
| `--lam` | weight of the student-teacher consistency loss | 0 (not run) |
| `--wd` | decoupled weight decay (AdamW) | 0.05 in the regularized runs |
| `--aug` | 3D: random shift of up to 2 voxels; random flips except on organ datasets | on in the regularized runs |
| `--dstop` | stop gradient steps on a dataset after N evaluations without a better validation AUC | 15 (ablation; did not help) |
| `--only` | train on the listed datasets only (one flag = single-task control) | |
| `--smoke` | 2 batches per dataset, 1 round | |

## Launch scripts

`scripts/runpod/01` to `06` are the scripts as run, in order. They assume a RunPod pod with a network volume at `/workspace` and end by stopping the pod; outside RunPod, use the commands in the top-level README and drop the `/workspace` paths and the `runpodctl` line.

| Script | Runs |
|---|---|
| `01_model_i_2d.sh` | (i) mixed schedule, then cyclic |
| `02_model_ii_3d.sh` | (ii) mixed, seeds 1 to 3; ACS control; cyclic |
| `03_model_iii_all18.sh` | (iii) tied; untied control |
| `04_3d_regularization_and_stopping.sh` | (ii) with weight decay and augmentation, seeds 1 to 3; per-dataset stopping |
| `05_3d_single_task_controls.sh` | single-task controls, with and without regularization, seed 1 |
| `06_3d_single_task_seeds_2_3.sh` | regularized single-task control, seeds 2 and 3 |

`setup.sh`, `download_data.py`, `smoke.sh`, `status.sh` and `collect.sh` are the helpers used on the pods.

## Results

`results/stepc_test_results_all_runs.csv` has one row per run and dataset (38 runs, 144 rows) with student and teacher test AUC and accuracy. `results/summarise_results.py` prints the tables of the report from it; its output is saved as `results/summary_tables.txt`.
