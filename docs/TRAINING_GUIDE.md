# Training guide

How to get the first valid result from the corrected pipeline.

## 1. Requirements

- **GPU.** The encoder has 88 M parameters. If memory runs out, lower `training.batch_size`. The
  original run took about 9 minutes per epoch, or 15 hours for 100 epochs, on an unrecorded GPU.
- **Disk.** Room for the videos plus 32 face crops of 299 px per video.
- The `facenet-pytorch` and `dlib` installation from the [README](../README.md#installation).

## 2. Data

1. Request FaceForensics++ through the form linked in the
   [official repository](https://github.com/ondyari/FaceForensics). Approval is up to the authors.
2. With their script, download the `c23` videos of the originals (`youtube`) and of `Deepfakes`,
   `Face2Face`, `FaceSwap` and `NeuralTextures`. Keep the folder layout. Leave out the
   `DeepFakeDetection` and `actors` videos, which the official split does not cover.
3. Copy `train.json`, `val.json` and `test.json` from that repository's `dataset/splits` to
   `data/splits`.
4. Download and unpack
   [shape_predictor_68_face_landmarks.dat.bz2](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
   to `data/`.

## 3. Trial run

Try about 20 originals and the fakes made from them, without `OFFICIAL_SPLIT`:

```bash
VIDEOS=data/ffpp_small LANDMARKS=data/shape_predictor_68_face_landmarks.dat \
  DATA=data/prepared_small CONFIG=configs/trial.yaml bash scripts/run_experiment.sh
```

Its metrics mean nothing. It shows that every step works on your machine. With so little training,
step 6 can stop with `All videos fall into one cluster`; the earlier steps have then still been checked.

## 4. Full runs

```bash
for seed in 0 1 2; do
  VIDEOS=data/ffpp LANDMARKS=data/shape_predictor_68_face_landmarks.dat \
    OFFICIAL_SPLIT=data/splits SEED=$seed bash scripts/run_experiment.sh
done
```

An interrupted run continues from its last epoch when started again. Repeat with
`CONFIG=configs/upstream_xception.yaml` for the baseline; it trains for 1,000 epochs, so budget for it
or lower `epochs` and say so.

Before spending GPU time, look at `labels/pseudo_label_report.json`:

| Sign | Meaning |
|---|---|
| `videos_per_cluster` very uneven | Clusters probably do not reflect real and fake |
| `seed_stability_ari` well below 1 | The clustering depends on its initialisation |
| `images_with_features` tiny | Most labels rest on a few frames |

## 5. Reporting

FF++ has four fakes per original, so **calling everything fake gives 80% accuracy**. Report balanced
accuracy and ROC-AUC, with mean and spread over the seeds, and the number of undecided videos.
`p_value_vs_chance` does not apply to this unbalanced set.

Each run folder holds everything to commit except the large files:

```bash
run=runs/default_seed0
mkdir -p experiments/ffpp_default_seed0
cp $run/split.csv $run/predictions.json $run/evaluation/* $run/model/config.yaml \
  $run/model/history.jsonl $run/labels/pseudo_label_report.json experiments/ffpp_default_seed0/
```

Then replace the status box and the results section of the README. If the result is still near chance,
report that: a careful negative result with this audit is worth more than an unsupported number.
