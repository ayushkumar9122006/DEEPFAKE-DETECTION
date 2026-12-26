# Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

| Task | Command |
|---|---|
| Lint and format | `ruff check .` and `ruff format .` |
| Types | `mypy` |
| Tests | `pytest` |
| Rescore the original results | `python scripts/audit_legacy_results.py` |
| Benchmark | `python scripts/benchmark.py` |

Tests use synthetic videos and a fake detector, so they need no dataset, GPU or dlib. One test needs a
GPU, and one needs `dlib` and `scikit-image`; both are skipped otherwise.
`tests/integration/test_legacy_equivalence.py` compares the encoder, loss and texture code with the
files in `legacy/`.

## Reproducibility

Python, NumPy and PyTorch are seeded from `seed`, including DataLoader workers. Each run stores
`config.yaml` and `history.jsonl`. Repeated CPU runs give identical losses. GPU runs can differ
slightly between devices, CUDA versions and PyTorch releases. `--resume` restores weights, optimizer
and labels, but not random-number state, so a resumed run is not bit-identical.

## Troubleshooting

| Message | Cause |
|---|---|
| `images fall into only N videos` | The manifest's `video_id` is wrong, often a prefix |
| `identity-disjoint split is impossible` | Chained face swaps; see [DATASETS.md](DATASETS.md#splits) |
| `Encoder features have collapsed` | Lower the learning rate or check the pseudo-labels |
| `All videos fall into one cluster` | The cohort is too uniform or the encoder is untrained |
| `close to a coin flip` | Correlation does not separate the clusters; do not trust the names |
| `fitted with a different checkpoint` | Run `dfd fit-authenticator` again |
