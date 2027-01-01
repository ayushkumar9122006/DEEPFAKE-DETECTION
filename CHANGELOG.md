# Changelog

## Unreleased

### Added
- `dfd split --official-dir` for the published FaceForensics++ split.
- `--manifest` and `--split` for `fit-authenticator` and `predict`, and a global `--seed`.
- `scripts/run_experiment.sh` and a [training guide](docs/TRAINING_GUIDE.md).
- README screenshots (`scripts/make_figures.py`), contribution and workflow sections.
- Issue and pull request templates, and a CI job for the package, script and audit.

### Removed
- The PDF of the IEEE paper, which may not be redistributed.

## 0.2.0

### Added
- Installable package with the `dfd` command for all stages, from videos to evaluation.
- Manifests that link each face crop to its video, and splits that are disjoint by source identity.
- Single-video prediction through a saved authenticator.
- Video-level metrics, pseudo-label quality metrics, plots, tests and CI.
- `scripts/audit_legacy_results.py`, which recomputes all numbers from the committed files.

### Fixed (relative to `legacy/2.Ours-Mod`)
- Pseudo-labels are voted per video instead of per file-name prefix.
- Texture filters use floating point instead of wrapping `uint8` arithmetic.
- Face crops reach the encoder as RGB at inference time.
- The learning-rate schedule advances; `selection_fraction` (formerly `--k`) has an effect.
- Training no longer crashes at the first periodic checkpoint.
- Inference uses the encoder that was trained, and loads its weights strictly.
- Unreadable images raise an error instead of becoming black training samples.

### Changed
- Original material moved from `Deepfake-Detection-main/` to `legacy/`. Only `.DS_Store` was removed.
- The model called "M2TR" is now named `m2tr_inspired`; its unused branch is gone.
