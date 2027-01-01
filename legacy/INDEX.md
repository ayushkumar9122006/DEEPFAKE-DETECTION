# Original material

This folder is the record of the original experiments (formerly
`Deepfake-Detection-main/`). Only `.DS_Store` and the copyrighted paper PDF were removed. The maintained code is in [`../src`](../src).

| Path | Content |
|---|---|
| `README.md` | Original project README |
| `1.Auther-Org/` | Upstream authors' code (Xception, KMeans) |
| `2.Ours-Mod/` | The project's fork: transformer encoder, GMM comparison, modified loss |
| `1-Modification/` | Empty placeholder files |
| `model.py`, `loss.py`, `model1.py` | Near or exact duplicates of files in the two folders above |
| `binary_classifier.py` | Stage 3 for the transformer encoder |
| `stage3.py` | Simplified Stage 3 that names clusters the opposite way round |
| `3.Our-Result/` | Pseudo-labels, logs and predictions. The folder `800k` holds 126,039 images |
| `ResizedVin/`, `5.Help/` | Further pseudo-label runs, plots, predictions and shell notes |
| `resultSHH/training.log` | Learning rate and duration for 79 epochs; no loss values |

The scripts do not run as they are. The reasons are listed in [`../docs/AUDIT.md`](../docs/AUDIT.md).
