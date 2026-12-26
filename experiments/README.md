# Experiments

| Path | Content | Regenerate with |
|---|---|---|
| `legacy_audit/predictions.csv` | Metrics of the seven original result files | `python scripts/audit_legacy_results.py` |
| `legacy_audit/pseudo_labels.csv` | Pseudo-label quality of five original runs | same |
| `legacy_audit/summary.json` | Train/test overlap and Stage 1 coverage | same |
| `benchmark_cpu.json` | Loss and encoder timing, original against refactored | `python scripts/benchmark.py --repeats 9` |

No model has been trained with the corrected pipeline yet. When one is, add a folder with
`config.yaml`, the split manifest, `history.jsonl`, `predictions.json`, `metrics.json` and the
commit hash.
