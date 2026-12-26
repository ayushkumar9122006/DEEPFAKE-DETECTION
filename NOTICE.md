# Origin of the code

This repository builds on work by others. **It has no licence yet**, because the terms of the
upstream code have not been confirmed.

| Part | Origin | Status |
|---|---|---|
| Three-stage method; `legacy/1.Auther-Org/` | Qiao et al., *Fully Unsupervised Deepfake Video Detection Via Enhanced Contrastive Learning*, IEEE TPAMI 2024. Code: `github.com/bestalllen/Unsupervised_DF_Detection` (address given in the paper) | No licence file was copied here. Confirm before redistributing. |
| Eye/teeth texture features (`lib/vaf_util.py`, reimplemented in `preprocessing/texture.py`) | Follows Matern et al. 2019, via the upstream code | Same |
| `legacy/*/backbones/efficientnet_pytorch/` (unused) | Appears to be the `EfficientNet-PyTorch` project | Original header and licence missing |
| `legacy/2.Ours-Mod/backbones/efficientnet_pytorch/vit.py` (unused) and the attention blocks in `model.py` | Appear to follow `vit-pytorch` | Original header and licence missing |
| `legacy/Fully_Unsupervised_...pdf` | IEEE copyright; the pages carry an institutional "Authorized licensed use limited to" notice | **Should not be redistributed in a public repository.** Link to the DOI instead. |

The work specific to this project is the transformer encoder, the 0.5-weighted loss, the GMM
comparison, the dataset runs under `legacy/3.Our-Result/`, and the package in `src/`.
