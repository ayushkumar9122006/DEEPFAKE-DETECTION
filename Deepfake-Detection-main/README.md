# DEEPFAKE VIDEO CLASSIFICATION

# Deepfake Video Classification

This project is an attempt to detect deepfake videos **without using labeled data**.

Instead of training a standard classifier, the idea here is to:

* extract useful patterns from faces
* group similar samples automatically
* learn better representations
* and finally decide whether a video is real or fake based on consistency

---

## What this project does

The pipeline is divided into 3 main stages:

### 1. Feature Extraction + Clustering

* Faces are detected using dlib (68 landmarks)
* Features are extracted mainly from:

  * eyes
  * mouth (especially teeth region)

These regions tend to show artifacts in fake videos.

Then:

* KMeans and GMM are applied
* Each image gets a pseudo label (0 or 1)

These labels are **not ground truth**, just cluster assignments.

---

### 2. Contrastive Learning

Now we train a model using these pseudo labels.

* Model: M2TR (transformer-based)
* Input: same image with 2 different augmentations
* Goal:

  * similar samples → closer in feature space
  * different samples → far apart

There is also a step where:

* only confident samples are selected
* labels get refined during training

Training runs for many epochs (~500+ sec per epoch based on logs)

---

### 3. Video-Level Prediction

For testing:

* frames are extracted from videos
* faces are detected using MTCNN
* features are extracted using trained encoder

Then the key idea:

> Real videos → consistent features across frames
> Fake videos → inconsistent features

So:

* Spearman correlation is computed between frames
* KMeans is applied again
* final label = REAL or FAKE

---

## Sample Outputs

### Clustering (Stage 1)

The clusters are not perfectly separated, but you can see some grouping patterns.

(GMM and KMeans plots are included in repo)

---

### Pseudo Labels

Example:

```json
{
  "369_face_004.jpg": "0",
  "321_face_005.jpg": "1"
}
```

These are generated automatically using clustering.

---

### Final Predictions

Example:

```json
[
  {"video_name": "957", "pred_label": "FAKE"},
  {"video_name": "480", "pred_label": "REAL"}
]
```

---

## Observations

* Eye and mouth regions carry useful signals
* Clustering alone is not enough (overlap exists)
* Contrastive learning improves separation
* Temporal consistency is a strong indicator for fake videos

---

## Limitations

* Depends on quality of pseudo labels
* Face detection failures affect results
* Not very reliable for short videos
* Clustering can be unstable sometimes

---

## How to run

### Stage 1

```bash
python Stage1.py --unlabeled_data_path <path> --face_detector_path <model> --output_path output/
```

### Stage 2

```bash
python Stage2.py --data_folder <data> --pseudo_label_file output/image_pseudo_labels.json
```

### Stage 3

```bash
python Stage3.py --test_data_path <videos> --checkpoint_path <model>
```

---

## Why I built this

Most deepfake detection models rely heavily on labeled datasets.

I wanted to try something different:

* can we detect deepfakes without labels?
* can temporal inconsistency alone be useful?

This project is an exploration of that idea.

---

## Future work

* try better clustering methods
* improve pseudo-label quality
* use video-level training instead of frame-level
* test on larger datasets

---

## Author

Ayush Kumar
https://github.com/ayushkumar9122006

