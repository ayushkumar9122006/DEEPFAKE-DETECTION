# Unsupervised Deepfake Video Detection

A pipeline that looks for deepfake videos without real/fake labels in training: it clusters facial
texture into pseudo-labels, trains a transformer on them with a contrastive loss, and separates videos
by how their features change from frame to frame.

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch 2.5+](https://img.shields.io/badge/pytorch-2.5%2B-ee4c2c)
[![CI](https://github.com/ayushkumar9122006/DEEPFAKE-DETECTION/actions/workflows/ci.yml/badge.svg)](https://github.com/ayushkumar9122006/DEEPFAKE-DETECTION/actions/workflows/ci.yml)

> **Status: research prototype without a working detector.** The original experiments score between
> 43% and 53% on balanced test sets, which is chance level. An audit traced this work back to several
> defects, now fixed, but no model has been retrained yet. See [Results](#results) and the
> [audit](docs/AUDIT.md).

## Overview

Supervised detectors need many labelled fakes and often fail on manipulation methods they have not
seen. Qiao et al. (IEEE TPAMI 2024) proposed a method that needs no labels. This project studies it
with a different encoder, and contributes:

- a ViT-style encoder with token fusion in place of Xception, and a loss that trusts pseudo-labels less;
- KMeans and GMM pseudo-labelling with diagnostics that need no ground truth;
- splits that keep source identities apart, and code that keeps ground truth out of training;
- prediction for a single video, where the original could only label a whole folder at once;
- a [reproducible audit](docs/AUDIT.md) of the original experiments.

## Method

```mermaid
flowchart LR
    A[Video] --> B[Face crops<br/>MTCNN]
    B --> C[Eye and teeth texture<br/>dlib + Laws filters]
    C --> D[KMeans or GMM]
    D --> E[Pseudo-label<br/>per video]
    E --> F[Contrastive training<br/>transformer encoder]
    B --> F
    F --> G[Cluster frame features]
    G --> H[Inter-frame<br/>Spearman correlation]
    H --> I[REAL / FAKE]
```

1. **Pseudo-labels.** Texture of eyes and teeth is clustered into two groups, and each video takes the
   majority group of its frames. The groups are anonymous: neither is called real or fake.
2. **Contrastive learning.** Two views of an image attract each other fully, images with the same
   pseudo-label by half, and everything else repels.
3. **Authentication.** Frame features of many unlabelled videos are clustered again. The cluster whose
   adjacent frames correlate *more* is called fake. This rule is an assumption taken from the paper.

No label is used up to and including step 3; labels are only used to evaluate.
[METHODOLOGY.md](docs/METHODOLOGY.md) has the equations, [ARCHITECTURE.md](docs/ARCHITECTURE.md) the
components.

**On the name M2TR:** the original scripts call the encoder "M2TR". It lacks the multi-scale attention
and frequency branch of the published M2TR, so it is called `m2tr_inspired` here. The repository
contains no CLIP model.

## Results

These are the original predictions, rescored from the committed files. They are the only results that
exist.

![No original result is significantly above chance](docs/images/legacy_accuracy.png)

| Test set | Videos | Accuracy | F1 (fake) |
|---|---:|---:|---:|
| FaceForensics++ (3 files) | 600 | 46.5 – 52.0% | 0.38 – 0.44 |
| Celeb-DF (2 files) | 600 | 43.3 – 44.2% | 0.32 – 0.39 |
| UADFV (2 files) | 98 | 42.9 – 53.1% | 0.44 – 0.45 |

Problems found, all addressed in the new code:

- The largest runs gave every frame of a manipulation method the same pseudo-label.
- All 600 FF++ test videos also appear in the 126,039-image training pool.
- Texture features suffered from integer overflow, and test images had red and blue swapped.
- Accuracies noted in the old scripts were obtained by swapping the labels afterwards.

Whether the corrected pipeline detects deepfakes is an open question until it is trained on the real
datasets. Per-file numbers are in [EVALUATION.md](docs/EVALUATION.md).

## Installation

```bash
git clone https://github.com/ayushkumar9122006/DEEPFAKE-DETECTION.git
cd DEEPFAKE-DETECTION
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

For CUDA, first install the matching PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).

Face detection needs `facenet-pytorch`. Its version limits are outdated, so install it without
dependencies. The texture stage needs `dlib`, which compiles from source and requires CMake and a C++
compiler:

```bash
pip install requests && pip install --no-deps facenet-pytorch==2.6.0
pip install -e ".[landmarks]"
```

Also download `shape_predictor_68_face_landmarks.dat` ([details](docs/DATASETS.md)).

## Usage

Settings come from a YAML file: `dfd --config configs/default.yaml <command>`. Without it, the same
values apply.

**1. Prepare data.** Labels are neither needed nor stored.

```bash
dfd preprocess --video-dir data/ffpp --dataset ffpp --output data/faces
dfd split --manifest data/faces/manifest.csv --output data/split.csv
```

**2. Create pseudo-labels.**

```bash
dfd texture --manifest data/split.csv --images data/faces \
  --landmarks data/shape_predictor_68_face_landmarks.dat --output artifacts/texture.npz
dfd pseudo-label --manifest data/split.csv --features artifacts/texture.npz --output artifacts/labels
```

**3. Train.** Checkpoints, configuration and history go to the output folder.

```bash
dfd train --labels artifacts/labels/pseudo_labels_train.json \
  --val-labels artifacts/labels/pseudo_labels_val.json \
  --images data/faces --output runs/m2tr_inspired
```

**4. Predict.** First fit the real/fake decision on a folder of unlabelled videos, then classify a file.

```bash
dfd fit-authenticator --video-dir data/cohort \
  --checkpoint runs/m2tr_inspired/best.pth --output artifacts/authenticator.npz
dfd predict --video path/to/video.mp4 \
  --checkpoint runs/m2tr_inspired/best.pth --authenticator artifacts/authenticator.npz
```

The output has this form (values from a software test with a tiny model, not a real detection):

```json
[{"video_id": "003", "label": "REAL", "score": 0.0, "correlation": 0.9997, "faces": 12}]
```

`score` is the share of frames in the fake cluster. It is not a probability and proves nothing about a
video on its own.

**Or run all steps at once** for FaceForensics++, including evaluation on the test split:

```bash
VIDEOS=data/ffpp LANDMARKS=data/shape_predictor_68_face_landmarks.dat \
  OFFICIAL_SPLIT=data/splits SEED=0 bash scripts/run_experiment.sh
```

The [training guide](docs/TRAINING_GUIDE.md) explains data access, hardware and how to report results.

**5. Evaluate.** `truth.csv` has the columns `video_id,label`.

```bash
dfd predict --video-dir data/test --checkpoint runs/m2tr_inspired/best.pth \
  --authenticator artifacts/authenticator.npz --output artifacts/predictions.json
dfd evaluate --predictions artifacts/predictions.json --labels data/truth.csv --output runs/eval
```

## Repository

```text
configs/        default, original-settings and upstream-baseline configurations
src/deepfake_detection/
  preprocessing/  datasets/  clustering/  models/  training/  inference/  evaluation/  utils/
  cli.py          the dfd command
scripts/        full experiment, audit of the original results, benchmark
tests/          unit and integration tests, including equivalence with the original code
experiments/    recomputed results and benchmark output
docs/           audit, training guide, methodology, architecture, datasets, evaluation, development
legacy/         the original project
```

## Limitations

- **No trained model** is available, and the method is unproven here.
- **The real/fake naming can invert.** If fakes correlate less between frames, all answers are wrong.
- **Stage 1 uses few frames.** It needs open eyes and visible teeth; in the original logs about 5% of
  the images qualified.
- **Clusters may capture something else,** such as compression, lighting or dataset origin.
- **One face per frame,** no alignment, no audio.
- **Cost.** The original run took about 9 minutes per epoch on a GPU of unrecorded type.

## Roadmap

1. Retrain on the official FF++ split with several seeds, next to the Xception baseline.
2. Measure float against legacy texture features, KMeans against GMM, and the 0.5 pair weight.
3. Evaluate on Celeb-DF and UADFV with encoder and authenticator frozen.
4. Start from a pretrained ViT; training 88 M parameters from scratch on 126k images is demanding.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). There is **no licence yet**:
parts derive from upstream code whose terms are unconfirmed, as explained in [NOTICE.md](NOTICE.md).

## References

- T. Qiao, S. Xie, Y. Chen, F. Retraint, X. Luo. Fully Unsupervised Deepfake Video Detection Via Enhanced Contrastive Learning. *IEEE TPAMI* 46(7), 2024. [doi:10.1109/TPAMI.2024.3356814](https://doi.org/10.1109/TPAMI.2024.3356814) (the method)
- J. Wang et al. M2TR: Multi-modal Multi-scale Transformers for Deepfake Detection. *ICMR*, 2022. [arXiv:2104.09770](https://arxiv.org/abs/2104.09770)
- P. Khosla et al. Supervised Contrastive Learning. *NeurIPS*, 2020. [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)
- A. Dosovitskiy et al. An Image is Worth 16x16 Words. *ICLR*, 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- F. Chollet. Xception: Deep Learning with Depthwise Separable Convolutions. *CVPR*, 2017.
- F. Matern, C. Riess, M. Stamminger. Exploiting Visual Artifacts to Expose Deepfakes and Face Manipulations. *WACV Workshops*, 2019.
- K. I. Laws. Textured Image Segmentation. USC IPI Tech. Rep. 940, 1980.
- K. Zhang et al. Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks. *IEEE Signal Processing Letters* 23(10), 2016.
- D. Arthur, S. Vassilvitskii. k-means++: The Advantages of Careful Seeding. *SODA*, 2007.
- A. P. Dempster, N. M. Laird, D. B. Rubin. Maximum Likelihood from Incomplete Data via the EM Algorithm. *JRSS B* 39(1), 1977.
- A. Rössler et al. FaceForensics++: Learning to Detect Manipulated Facial Images. *ICCV*, 2019.
- Y. Li et al. Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics. *CVPR*, 2020.
- X. Yang, Y. Li, S. Lyu. Exposing Deep Fakes Using Inconsistent Head Poses. *ICASSP*, 2019. (UADFV)
