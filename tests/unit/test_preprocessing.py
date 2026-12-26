from pathlib import Path

import cv2
import numpy as np
import pytest

from deepfake_detection.preprocessing.extract import extract_faces, make_video_id
from deepfake_detection.preprocessing.faces import crop_face, square_box
from deepfake_detection.preprocessing.texture import (
    FEATURE_NAMES,
    convex_mask,
    laws_energy,
    texture_features,
)
from deepfake_detection.preprocessing.video_reader import VideoError, iter_frames, list_videos
from tests.conftest import centre_detector, no_face_detector, write_video


def test_reads_every_frame_as_rgb(video):
    frames = list(iter_frames(video))
    assert [i for i, _ in frames] == list(range(12))
    red, _, blue = frames[0][1].reshape(-1, 3).mean(0)
    assert red > 150 > 50 > blue


def test_uniform_sampling_covers_the_video(video):
    assert [i for i, _ in iter_frames(video, 4)] == [0, 4, 7, 11]
    assert len(list(iter_frames(video, 100))) == 12


def test_invalid_videos_are_rejected(tmp_path):
    empty, corrupt, text = (tmp_path / n for n in ("empty.mp4", "corrupt.mp4", "notes.txt"))
    empty.touch()
    corrupt.write_bytes(b"not a video" * 100)
    text.write_text("x")
    for path in (empty, corrupt, text, tmp_path / "missing.mp4"):
        with pytest.raises(VideoError):
            list(iter_frames(path))


def test_list_videos_is_recursive_and_sorted(tmp_path):
    for name in ("b/2.avi", "a/1.MP4", "a/readme.txt"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    assert [p.name for p in list_videos(tmp_path)] == ["1.MP4", "2.avi"]


@pytest.mark.parametrize("box", [(-20, -20, 30, 30), (80, 40, 130, 70), (0, 0, 100, 60)])
def test_crop_box_stays_inside_image(box):
    x, y, side = square_box(box, 100, 60)
    assert x >= 0 and y >= 0 and side > 0
    assert x + side <= 100 and y + side <= 60


def test_crop_keeps_rgb_order_and_size():
    image = np.zeros((100, 100, 3), np.uint8)
    image[..., 0] = 255
    face = crop_face(image, centre_detector, size=48)
    assert face.shape == (48, 48, 3)
    assert face[..., 0].min() == 255 and face[..., 2].max() == 0
    assert crop_face(image, no_face_detector) is None


def test_extraction_tracks_videos_and_failures(tmp_path):
    root = tmp_path / "videos"
    write_video(root / "real" / "000.avi")
    write_video(root / "fake" / "000.avi")
    (root / "broken.avi").write_bytes(b"garbage")
    records, statuses = extract_faces(root, tmp_path / "out", "demo", centre_detector, 4, 32)
    assert {s.video_id: s.status for s in statuses} == {
        "broken": "unreadable",
        "fake__000": "ok",
        "real__000": "ok",
    }
    assert len(records) == 8
    saved = cv2.imread(str(tmp_path / "out" / records[0].image))
    assert saved[..., 2].mean() > 150  # still red after the BGR round trip

    _, statuses = extract_faces(root, tmp_path / "none", "demo", no_face_detector, 4, 32)
    assert {s.status for s in statuses} == {"unreadable", "no_face"}


def test_video_id_is_a_safe_path_component():
    root = Path("/data")
    assert make_video_id(root / "a b" / "..x;rm.mp4", root) == "a-b__..x-rm"
    assert "/" not in make_video_id(root / "x" / "y" / "z.mp4", root)


def _face_with_landmarks(open_mouth=True):
    rng = np.random.default_rng(0)
    face = rng.integers(60, 200, (200, 200, 3), dtype=np.uint8)
    points = np.zeros((68, 2), int)
    for start, x in ((36, 50), (42, 120)):
        points[start : start + 6] = [
            (x, 70), (x + 10, 60), (x + 20, 60), (x + 30, 70), (x + 20, 80), (x + 10, 80)
        ]  # fmt: skip
    gap = 12 if open_mouth else 0
    points[60:68] = [
        (70, 140), (85, 140 - gap), (100, 140 - gap), (115, 140 - gap),
        (130, 140), (115, 140 + gap), (100, 140 + gap), (85, 140 + gap),
    ]  # fmt: skip
    return face, points


def test_texture_features():
    face, points = _face_with_landmarks()
    vector = texture_features(face, points)
    assert vector.shape == (len(FEATURE_NAMES),) == (18,)
    assert np.isfinite(vector).all() and (vector > 0).all()
    assert texture_features(*_face_with_landmarks(open_mouth=False)) is None
    with pytest.raises(ValueError):
        texture_features(face, points[:5])


def test_float_texture_is_invariant_to_brightness_offset_but_legacy_wraps():
    rng = np.random.default_rng(0)
    base = rng.integers(100, 110, (64, 64, 1), dtype=np.uint8).repeat(3, axis=2)
    fixed = laws_energy(base)
    np.testing.assert_allclose(fixed, laws_energy(base + 50), rtol=1e-3)
    # +-5 grey levels of noise should not reach the saturation level of 255.
    assert laws_energy(base, "legacy_uint8").mean() > 1.5 * fixed.mean()


def test_convex_mask_clips_points_outside_image():
    mask = convex_mask((10, 10), np.array([(-5, -5), (50, -5), (50, 50), (-5, 50)]))
    assert mask.all()
