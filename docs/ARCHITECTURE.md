# Architecture

```mermaid
flowchart TD
    V[Videos] --> P[preprocess: sample frames, MTCNN crop]
    P --> M[(faces + manifest.csv)]
    M --> S[split: disjoint source identities]
    S --> T[texture: dlib landmarks, Laws energy]
    T --> C[pseudo-label: KMeans or GMM, vote per video]
    C --> L[(pseudo_labels_train / val.json)]
    L --> R[train: contrastive loss]
    M --> R
    R --> K[(checkpoint)]
    U[Unlabelled cohort videos] --> F[fit-authenticator]
    K --> F
    F --> A[(authenticator.npz)]
    N[New video] --> I[predict]
    K --> I
    A --> I
    I --> O[REAL / FAKE / UNDECIDED]
    O --> E[evaluate]
    G[Ground truth] --> E
```

Ground truth enters only at `evaluate`. The manifest has no label column, and a test checks that no
other package imports `evaluation`.

| Package | Responsibility |
|---|---|
| `preprocessing` | Video decoding, face crops (`faces.py`), Laws texture features (`texture.py`) |
| `datasets` | Manifest, file-name parsing, splits, PyTorch dataset |
| `clustering` | KMeans/GMM, video vote, label-free diagnostics |
| `models` | `m2tr_inspired` and `xception` encoders |
| `training` | Loss, confident-sample selection, trainer, checkpoints |
| `inference` | Frame features, authenticator |
| `evaluation` | Ground truth, metrics, plots |

## Encoder: `m2tr_inspired`

Input `(N, 3, 224, 224)`. A 16x16 patch convolution gives 196 tokens of size 768. A class token and
learned positions are added, and a residual `Conv1d(kernel=3)` mixes neighbouring tokens. Twelve
pre-norm transformer blocks (12 heads, MLP 3072) follow. The class token is the **encoder** feature
(768). A head `LayerNorm-Linear-ReLU-Linear` gives the **projection** (128). It has 88.2 M parameters
and is trained from random initialisation.

The published M2TR (Wang et al., 2022) uses attention over several patch scales, a frequency branch
and cross-modality fusion. None of these exist here, hence the name.

## Files

- **Checkpoint**: weights, optimizer, epoch, full configuration, metrics, experiment id and the
  active labels. `best.pth` has the lowest validation *pseudo-label* loss, `last.pth` is the latest.
- **Authenticator**: two centroids, which one is FAKE, the mean correlation of each cluster, and the
  SHA-256 of the checkpoint. `predict` refuses a different checkpoint.

Original checkpoints load with `--config`; they carry no configuration of their own.
