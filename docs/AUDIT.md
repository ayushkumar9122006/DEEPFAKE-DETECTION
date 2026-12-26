# Audit of the original repository

Everything below was checked by running the original code or by recomputing numbers from the
committed files. `python scripts/audit_legacy_results.py` reproduces the figures.

## Results

| Claim | Finding |
|---|---|
| CLIP ViT-B/32, 93.10% accuracy, 98.54% ROC-AUC | **No trace** of CLIP, or of these numbers, in code, logs, results or the Git history. ROC-AUC could not have been computed: the prediction files contain labels without scores. |
| 1,298 evaluation videos | **Confirmed**: 600 (FF++) + 600 (Celeb-DF) + 98 (UADFV). |
| About 126,000 face images | **Confirmed**: 126,039 pseudo-labelled FF++ crops from 3,995 videos. |
| 56.67% and 55.83% on Celeb-DF, 53.5% on FF++ (script comments) | **Inverted.** The files give 43.33%, 44.17% and 46.50%. The higher figures result from swapping REAL and FAKE after comparing with ground truth. |
| M2TR | The model is a ViT with a token convolution, not the published M2TR (see below). |

## Methodological defects

1. **One pseudo-label per manipulation method.** In the 26k, 32k and 126k runs "the video" was the
   first token of the file name. `DF_033_097_0012_face_0.png` became video `DF`, so all 25,362
   Deepfakes crops share a label. The logs say "Generated pseudo labels for 5 videos". These runs
   also received real/fake information through the file names, which the high agreement of the 26k
   and 32k labels (ARI 0.60) reflects. The later two-token rule fixes this for FF++ but still merges
   different DFD scenes of one actor and different Celeb-DF clips of one identity pair.
2. **Training and test share videos.** All 600 FF++ test videos are in the 126k pool. Any encoder
   trained on that pool has seen them. No split file exists.
3. **Labels cover few images.** In the logged runs about 5% of the images yielded texture features
   (1,346 of 26,547 and 1,613 of 32,978). The rest had no detectable face, or closed eyes or mouth.
4. **A ground-truth label file in pseudo-label format** (`800k/.../image_pseudo_labels_true.json`)
   sits next to the pseudo-labels. Nothing records whether a model was trained with it.
5. **GMM was never used.** It was fitted and plotted, but only KMeans labels were saved.
6. **The README and `stage3.py` name clusters the other way round** from the paper and
   `Stage3.py`, which call the cluster with the *higher* inter-frame correlation fake.

## Implementation defects

| Where (`legacy/2.Ours-Mod`) | Defect | Effect |
|---|---|---|
| `lib/vaf_util.py` `preprocess_image` | `uint8` subtraction wraps around | 43% of pixels of a test photograph; its 18 features fall between 65 and 118 instead of 4 and 1,619 |
| `lib/test_util.py` `get_crop` | Crops from the BGR frame | Red and blue swapped at test time only |
| `Stage3.py` | Imports `ECL`, which `model.py` does not define | `ImportError` |
| `Stage2.py` | Uses undefined `args.output_dir` | Crash at epoch 10 |
| `Stage2.py` | `scheduler.step()` commented out | Constant rate of 4e-5; `--learning_rate` ignored |
| `Stage2.py` | `--k`, `--backbone`, `--dim`, ... parsed but ignored | Runs differ from their command lines |
| `model.py` | Multi-scale branch computed, then discarded | 4.7 M of 93 M parameters never train |
| `data/dataset.py` | Unreadable images become black squares | Silent label noise |
| `../binary_classifier.py` | Falls back to `strict=False` | Can evaluate a partly random encoder |

The training log does show a working one-cycle schedule, so it came from another version of
`Stage2.py`. It ends after 79 of 100 epochs, without loss values.

## Missing

Checkpoints, datasets, split definitions, dependency list, licence, tests, loss history, and a record
of which model produced `Res-UADFV/test_result.json`. The committed predictions therefore cannot be
reproduced, only rescored.
