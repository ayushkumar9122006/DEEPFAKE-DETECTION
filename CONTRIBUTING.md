# Contributing

1. Set up the environment as described in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
2. Create a branch and keep each pull request to one topic.
3. Run `ruff check . && ruff format --check . && mypy && pytest`.
4. Add a test for every behaviour change.

Use the issue templates to report a bug or an experiment result.

Rules that protect the research claims:

- Code under `preprocessing`, `datasets`, `clustering`, `models`, `training` and `inference` must
  not use ground truth. A test enforces that they do not import `evaluation`.
- New results need the configuration, the split manifest, the commit and the raw prediction file.
- Never flip predictions after looking at the test labels.
- Do not commit datasets, face crops or checkpoints.
- Leave `legacy/` unchanged: it is the record of the original experiments.
