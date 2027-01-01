# Datasets

No dataset is included. Each needs an access request or acceptance of its terms from its authors.

| Dataset | Evidence of use in this repository | Naming |
|---|---|---|
| FaceForensics++ (Rössler et al., 2019) | Pseudo-labels (DF, F2F, FS, NT, original), 600 test videos | real `033`, fake `033_097` |
| DeepFakeDetection (Google/Jigsaw, distributed with FF++) | Part of the 26k and 32k runs; a few prediction files | scenes such as `01_02__walk_down_hall` |
| Celeb-DF (Li et al., 2020) | 600 test videos (300 real, 300 fake) | real `id4_0003` or `00248`, fake `id4_id9_0006` |
| UADFV (Yang et al., 2019) | 98 test videos (49 real, 49 fake) | real `0047`, fake `0047_fake` |

Request pages: [FaceForensics++](https://github.com/ondyari/FaceForensics) ·
[Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics). UADFV is distributed by its authors.

Stage 1 also needs `shape_predictor_68_face_landmarks.dat` from
[dlib.net/files](https://dlib.net/files/). It was trained on iBUG 300-W, whose licence excludes
commercial use.

## Verified sample counts

| Run | Images | Videos |
|---|---:|---:|
| `3.Our-Result/26k` | 26,547 | 2,663 |
| `3.Our-Result/32k` | 32,978 | 2,661 |
| `3.Our-Result/800k` (the name is misleading) | 126,039 | 3,995 |
| `5.Help/Stage48k` | 38,136 | 1,589 |
| `ResizedVin` | 25,860 | 1,544 |

## Preparation

`dfd preprocess` searches a folder for videos, samples 32 frames uniformly, and keeps the largest face
MTCNN finds with at least 0.9 confidence. The crop is a square 1.3 times the detection, resized to
299 px. There is no alignment. Outputs:

- `manifest.csv`: `image, video_id, frame, dataset, split`
- `video_status.json`: `ok`, `no_face` or `unreadable` for every video

For existing crops named like the original ones, use `dfd index` instead.

## Splits

An FF++ fake `033_097` contains material from the originals 033 and 097. `dfd split` therefore puts
videos connected through shared identities into the same split (72/14/14 by default). It stops with an
error when this is impossible, as for Celeb-DF, where the swaps chain almost all identities together.
Use the official test list there, or `--group-by video` and report that identities overlap.

Results comparable with other papers require the official FF++ split. Download `train.json`, `val.json`
and `test.json` from the `dataset/splits` folder of the FaceForensics repository and run
`dfd split --official-dir <folder> ...`.
