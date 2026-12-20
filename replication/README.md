# Replication of the MedMNIST v2 baselines

90 runs: 18 datasets × 5 seeds, with the authors' code at commit `70b6b3a7ad7afddff1df2a3b735235830fbdb142` of <https://github.com/MedMNIST/experiments>. No training code was written for this part.

| Path | Contents |
|---|---|
| `notebooks/01_…` to `05_…` | The Colab notebooks that launched the runs, in the order used, with their outputs kept. Each opens with a description and has a short note before every step. |
| `results/all_runs_90.csv` | One row per run: dataset, run, test AUC, test accuracy, wall time, GPU, source (Colab or RunPod). |
| `results/summary_steps_a_b_all_18_datasets.csv` | Per dataset: the five runs, mean, sample standard deviation, the paper's value and the difference. |
| `results/colab/` | The files as written by the notebooks to Google Drive, including library versions for each GPU type. |
| `logs_runpod/` | Console logs and the authors' training logs for the 12 runs made on RunPod (OCTMNIST and PathMNIST runs 1 to 5, TissueMNIST runs 4 and 5). |

Notes

- The values recorded are the **test** AUC and accuracy that the authors' script prints for the checkpoint with the best validation AUC. Validation values are stored separately and are not used in any table.
- Deviations from the released code (the ACSConv keyword fix, the CPU thread limit on RunPod, the size of two test sets) are listed in `results/colab/deviations.txt`, `logs_runpod/deviations.txt` and Section 1 of the report.
- The notebooks mount Google Drive and write to the folder named in `PROJECT`; change that variable to run them elsewhere.
