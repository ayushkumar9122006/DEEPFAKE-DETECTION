# Evaluation

The unit is the **video**. FAKE is the positive class. Videos with fewer than three valid
frame-to-frame correlations are `UNDECIDED`; they are counted separately and excluded from metrics.

```bash
dfd evaluate --predictions predictions.json --labels truth.csv --output runs/eval
```

`truth.csv` has the columns `video_id,label` with `real` or `fake`. For files that follow a dataset's
own names, `--dataset ffpp|celebdf|uadfv` replaces `--labels`. The original result files are accepted
too.

## Metrics

| Metric | Meaning |
|---|---|
| Accuracy, with 95% Wilson interval | Share of correct videos |
| `p_value_vs_chance` | Exact binomial test against 50%; only meaningful for balanced sets |
| Balanced accuracy | Mean of recall on real and on fake videos |
| Precision, recall, F1 | For FAKE |
| FPR, FNR | Real videos called fake; fake videos called real |
| ROC-AUC, PR-AUC | Ranking by score; needs scores |

An AUC far below 0.5 means that the clusters were named the wrong way round. Report it as it is.

Pseudo-label quality uses the adjusted Rand index (0 for random clusters, 1 for identical ones),
normalised mutual information, and purity. Purity can never fall below the majority-class share, so
the baseline is reported next to it. These describe the clusters, not the detector.

## Aggregation and threshold

The score of a video is the share of its frames in the FAKE cluster, and more than half means FAKE.
This majority vote comes from the original method and has no tuned threshold. The score is **not a
probability**: 1.0 says that all frames landed on one side of a boundary, not that the video is
certainly manipulated.

## Results recomputed from the original files

![Accuracy of the original predictions](images/legacy_accuracy.png)

| Test set | Encoder (from script comments) | n | Acc. | Precision | Recall | F1 | Accuracy in comments |
|---|---|---:|---:|---:|---:|---:|---:|
| FF++ (`org_df`) | Original | 600 | 52.0% | 0.536 | 0.300 | 0.385 | – |
| FF++ (`org_f2f`) | Original | 600 | 51.5% | 0.527 | 0.297 | 0.380 | 51.5% |
| FF++ (`uadfv_df`) | UADFV | 600 | 46.5% | 0.461 | 0.417 | 0.438 | 53.5% (inverted) |
| Celeb-DF (`org`) | Original | 600 | 44.2% | 0.408 | 0.260 | 0.318 | 55.83% (inverted) |
| Celeb-DF | UADFV | 600 | 43.3% | 0.421 | 0.357 | 0.386 | 56.67% (inverted) |
| UADFV (`org`) | Original | 98 | 53.1% | 0.545 | 0.367 | 0.439 | – |
| UADFV | not recorded | 98 | 42.9% | 0.434 | 0.469 | 0.451 | – |

No file is significantly above chance; both Celeb-DF files are significantly below it (p < 0.01).
ROC-AUC and PR-AUC cannot be computed because the files hold no scores.

![Agreement of pseudo-labels with ground truth](images/legacy_pseudo_labels.png)

Grey runs gave each manipulation method a single label, so their agreement partly comes from the file
names and is not evidence for the clustering.

## Protocol for a valid experiment

1. Split by identity, or use the official split. Fit Stage 1 and Stage 2 on training videos only.
2. Fix every hyperparameter before looking at labelled results.
3. Fit the authenticator on unlabelled training or validation videos and predict the test set once.
4. Repeat with several seeds. Report each dataset separately, including undecided videos.
5. For cross-dataset results, keep the encoder **and** the authenticator fixed. Refitting on the target
   videos is transductive adaptation and has to be labelled as such.
6. Compare with `configs/upstream_xception.yaml` under the same split.
