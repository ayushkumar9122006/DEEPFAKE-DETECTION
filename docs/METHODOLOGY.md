# Methodology

The three-stage method is that of Qiao et al. (2024). This project changes the encoder and the loss
weighting, and adds GMM clustering, leakage-safe splits and single-video prediction.

## What "unsupervised" means here

| Step | Uses real/fake labels? |
|---|---|
| Texture features, KMeans/GMM, pseudo-labels | No |
| Contrastive training, sample selection, best checkpoint | No (pseudo-labels only) |
| Naming a cluster FAKE | No, but relies on an assumption about inter-frame correlation |
| Evaluation | Yes |

Choosing hyperparameters by looking at labelled metrics would be supervision. So would flipping the
predictions when accuracy falls below 50%.

## Stage 1: pseudo-labels

**Features.** For faces with open eyes and mouth, the image is made locally zero-mean (15x15 window)
and filtered with 5x5 Laws kernels, outer products of L5, E5, S5 and R5. The energy is the local mean
(10x10) of the absolute response. Mirrored kernel pairs are averaged. The nine energies are averaged
over the eyes and over the teeth, the brighter of two intensity clusters in the mouth, giving 18
values.

**KMeans** assigns each image to the nearest of two centroids, minimising

$$\sum_i \lVert x_i - \mu_{c(i)} \rVert^2 .$$

It is a hard assignment and favours round clusters of similar size. It depends on feature scale, so
features are standardised by default.

**GMM** models $p(x) = \sum_k \pi_k\,\mathcal N(x; \mu_k, \Sigma_k)$, fitted with EM. It yields
posteriors $p(k \mid x)$ and allows elongated clusters, at the cost of more parameters. Select it with
`clustering.method: gmm`. The original scripts only plotted it.

Two clusters need not correspond to real and fake. Lighting, resolution, compression or skin tone can
dominate texture. `pseudo_label_report.json` lists balance, silhouette, stability across seeds and
vote agreement, none of which prove that the clusters mean real and fake.

```text
fit scaler and clusterer on training images with features
for each training and validation video:
    label      = majority cluster of its images
    agreement  = share of images in that cluster
    if agreement >= min_video_confidence: give the label to all images of the video
```

Clusters are fitted on training videos. Test videos are never touched.

## Stage 2: contrastive training

Each image gives two augmented views, so a batch holds $2N$ normalised projections $z_i$. With
temperature $\tau = 0.07$:

$$\mathcal L = -\frac{1}{2N}\sum_i \frac{\sum_{j\ne i} w_{ij}\,\log
\frac{\exp(z_i\cdot z_j/\tau)}{\sum_{k\ne i}\exp(z_i\cdot z_k/\tau)}}{\sum_{j\ne i} w_{ij}}$$

- $w_{ij}=1$ for the other view of the same image,
- $w_{ij}=0.5$ for a different image with the same pseudo-label,
- $w_{ij}=0$ otherwise. All other samples act as negatives; there is no hard-negative mining.

With 1.0 in place of 0.5 this is SupCon (Khosla et al., 2020), as used upstream. The lower weight
trusts noisy pseudo-labels less than augmentation pairs. Whether it helps has not been measured.

**Confident samples.** Every `selection_interval` epochs, KMeans re-clusters the projections of all
training images. The `selection_fraction` closest to each centroid by cosine distance form the next
training set, with the new cluster as label. This can also reinforce early mistakes.

## Stage 3: naming real and fake

1. Encode each detected face, by default with the feature before the projection head, as the paper
   recommends.
2. KMeans splits the frames of all cohort videos into two clusters. A video joins the cluster holding
   most of its frames.
3. For each video, average the Spearman correlation of adjacent frame features.
4. The cluster with the **higher** mean correlation is FAKE.

Step 4 follows the paper, which reports that real faces move more naturally and so vary more between
frames. The original README stated the opposite. The rule cannot be checked without labels, and if it
fails every prediction is inverted. That may be what the below-chance Celeb-DF results show.
`fit-authenticator` warns when the two correlations do not differ significantly.

The original scripts could only label a whole folder of test videos at once. Here the centroids and
the cluster naming are saved, so one new video can be classified. The cohort should resemble the
videos to be classified and contain both real and fake ones.
