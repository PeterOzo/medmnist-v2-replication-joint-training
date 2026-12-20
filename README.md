# MedMNIST v2: replication and one model for all 18 datasets

Code, logs and results for two pieces of work on [MedMNIST v2](https://medmnist.com/) (Yang et al., *Scientific Data* 2023):

1. **Replication.** ResNet-50 (224) on each of the 12 MedMNIST2D datasets and ResNet-50 + 3D on each of the 6 MedMNIST3D datasets, five runs each (90 runs), using the authors' released code.
2. **Joint training.** One ResNet-50 trained on (i) all 12 2D datasets, (ii) all 6 3D datasets, and (iii) all 18 datasets together, with a separate linear head and separate batch-normalization parameters per dataset and a moving-average teacher.

The full write-up is in [`report/report.pdf`](report/report.pdf) (16 pages).

![Method](report/method_figure.png)

## Results

All numbers are **test-set** AUC / accuracy. Every value below can be regenerated from the CSV files in this repository (see "Reproducing the tables").

### Replication (five runs per dataset)

| | Paper | This repository |
|---|---|---|
| ChestMNIST AUC | 0.773 | 0.771 ± 0.005 |
| ChestMNIST ACC | 0.948 | 0.947 ± 0.000 |
| Metric means within 0.01 of the paper | | 27 of 36 |
| Datasets within 0.01 on both metrics | | 11 of 18 |

Per-dataset means, standard deviations and all 90 runs: [`replication/results/`](replication/results).

### Joint training (mean over the datasets each model covers)

| Model | Seeds | Joint AUC / ACC | Single-task AUC / ACC |
|---|---|---|---|
| (i) one model, 12 2D datasets | 1 | 0.921 / 0.824 | 0.919 / 0.811 |
| (ii) one model, 6 3D datasets | 3 | 0.839 ± 0.004 / 0.767 | 0.862 / 0.791 |
| (ii) + weight decay and augmentation | 3 | 0.920 ± 0.003 / 0.850 | 0.910 ± 0.010 / 0.838 (same code and regularization) |
| (iii) one model, all 18 datasets | 1 | 0.893 / 0.814 | 0.900 / 0.805 |

Single-task numbers are the replication means above, except in the regularized row, where both sides were trained with the code in this repository (three seeds each).

What the results do and do not support:

- One 2D model matches twelve single-task models (one seed).
- With the same regularization, one 3D model is level with or slightly ahead of six single-task models (+0.010 AUC, standard error about 0.006) and much steadier across seeds. It is behind on SynapseMNIST3D in every seed.
- Most of the gain on 3D comes from the regularization, not from joint training.
- The 18-dataset model keeps the 2D performance but is 0.027 AUC below single-task training on the 3D datasets. It has not yet been retrained with the regularization.
- Models (i) and (iii) rest on one seed. No hyperparameter was tuned. The consistency loss between student and teacher is implemented (`--lam`) but was not run.

## Repository layout

```
replication/           Steps (a), (b): the authors' code, run unchanged
  notebooks/           Colab notebooks that launched the runs, with their outputs
  results/             all_runs_90.csv, per-dataset summary, per-GPU library versions
  logs_runpod/         console and training logs of the 12 runs made on RunPod
joint_training/        Step (c): one model for many datasets
  jointmnist.py        script as run for models (i), (ii), (iii) and their controls
  jointmnist_v2.py     adds --wd, --aug, --dstop, --only (regularization, single-task control)
  scripts/runpod/      launch scripts exactly as run, in order 01 to 06
  results/             test results of all 38 runs and the script that summarizes them
report/                LaTeX source, figures and PDF of the report
results_spreadsheet/   per-dataset performance table (replication and joint models)
```

## Requirements

```
pip install -r requirements.txt
```

Python 3.10 or later and a CUDA GPU. The joint-training runs used PyTorch 2.8.0 on NVIDIA A100 80 GB cards. The datasets are downloaded by the `medmnist` package on first use (about 2 GB for all 18 at 28 pixels), or with `joint_training/scripts/runpod/download_data.py`, which also checks the MD5 sums.

## Replication: commands

The training code is the authors', from <https://github.com/MedMNIST/experiments> at commit `70b6b3a7ad7afddff1df2a3b735235830fbdb142`. It is not copied here.

```bash
# 2D, in MedMNIST2D/
python train_and_eval_pytorch.py --data_flag chestmnist --model_flag resnet50 --resize \
    --as_rgb --download --num_epochs 100 --batch_size 128

# 3D, in MedMNIST3D/  (add --shape_transform for adrenalmnist3d and vesselmnist3d)
python train_and_eval_pytorch.py --data_flag organmnist3d --model_flag resnet50 --conv Conv3d \
    --pretrained_3d i3d --as_rgb --download --num_epochs 100 --batch_size 32
```

The notebooks in `replication/notebooks/` clone the repository at that commit, apply the one-word ACSConv fix described in the report, run these commands for each dataset and seed, and parse the test AUC and accuracy from the authors' log. See [`replication/README.md`](replication/README.md).

## Joint training: commands

```bash
cd joint_training

# quick check on the real data: 2 batches per dataset, 1 round
python jointmnist_v2.py --model j18 --schedule mixed --smoke --out runs/smoke

# (i) one model for the 12 2D datasets
python jointmnist.py --model j12 --schedule mixed --rounds 100 --out runs/j12_mixed_seed1

# (ii) one model for the 6 3D datasets
python jointmnist.py --model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1 --seed 1 --out runs/j6_mixed_seed1

# (ii) with weight decay and augmentation
python jointmnist_v2.py --model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1 \
    --wd 0.05 --aug --seed 1 --out runs/j6_reg_seed1

# single-task control with the same code and regularization
python jointmnist_v2.py --model j6 --schedule mixed --rounds 100 --umax 0 --eval_every 1 \
    --only synapsemnist3d --wd 0.05 --aug --seed 1 --out runs/single_reg_synapsemnist3d_seed1

# (iii) one model for all 18 datasets, and its untied control
python jointmnist.py --model j18 --schedule mixed --rounds 100 --out runs/j18_mixed_seed1
python jointmnist.py --model j18_untied --schedule mixed --rounds 100 --out runs/j18untied_mixed_seed1
```

Each run writes `results.csv` (test AUC and accuracy per dataset, student and teacher), `history.json`, `log.txt` and `config.json` to its `--out` folder. The checkpoint tested is the round with the best mean validation AUC; the test set is used only for the final evaluation. Options are documented in `python jointmnist_v2.py --help` and in [`joint_training/README.md`](joint_training/README.md).

Compute: about 262 GPU-hours for the 90 replication runs and about 40 GPU-hours for the joint-training runs.

## Reproducing the tables

```bash
cd joint_training/results
python summarise_results.py        # prints the joint-training tables from stepc_test_results_all_runs.csv
```

`replication/results/summary_steps_a_b_all_18_datasets.csv` holds the replication table (per-run values, mean, sample standard deviation, difference from the paper).

## Trained weights

Checkpoints are not included in this repository. Every reported number comes from the per-run result files, which are included.

## Known limitations

- The replication used several GPU types and two PyTorch versions; three accuracy gaps (PneumoniaMNIST, OCTMNIST, OrganAMNIST) are larger than my run-to-run spread and their cause is not established.
- The current `medmnist` files hold slightly fewer OrganCMNIST and OrganSMNIST test images than the paper's table.
- The joint 3D models read one input channel; the replication 3D runs used three copies of it (`--as_rgb`).
- In four runs the teacher's accuracy on AdrenalMNIST3D collapsed while its AUC did not; teacher accuracy is not used as evidence.

## References

- J. Yang et al. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10:41, 2023. [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
- D. Ma, J. Pang, M. B. Gotway, J. Liang. Foundation Ark: accruing and reusing knowledge for superior and robust performance. MICCAI 2023. [doi:10.1007/978-3-031-43907-0_62](https://doi.org/10.1007/978-3-031-43907-0_62)
- J. Yang et al. Reinventing 2D convolutions for 3D images. *IEEE JBHI*, 2021. [doi:10.1109/jbhi.2021.3049452](https://doi.org/10.1109/jbhi.2021.3049452)

The full reference list is in the report.

## Author

Peter Chika Ozo-ogueji · [ORCID 0009-0003-7898-4644](https://orcid.org/0009-0003-7898-4644)

The MedMNIST datasets and the authors' training code keep their own licenses; see their repositories.
