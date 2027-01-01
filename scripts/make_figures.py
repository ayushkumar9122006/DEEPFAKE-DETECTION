"""Regenerate the README images from real program output.

    python scripts/make_figures.py --landmarks data/shape_predictor_68_face_landmarks.dat

The face is the NASA portrait of Eileen Collins shipped with scikit-image (public domain). It is a
real photograph, used only to show what each preprocessing step computes. Needs scikit-image,
dlib and facenet-pytorch.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import dlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skimage.data
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from deepfake_detection.preprocessing.faces import MTCNNDetector, crop_face
from deepfake_detection.preprocessing.texture import convex_mask, laws_energy

REPO = Path(__file__).resolve().parents[1]
IMAGES = REPO / "docs" / "images"


def preprocessing_figure(landmarks: str) -> None:
    photo = skimage.data.astronaut()
    face = crop_face(photo, MTCNNDetector(), size=299)
    if face is None:
        raise RuntimeError("No face found in the sample photograph")
    detector = dlib.get_frontal_face_detector()
    shape = dlib.shape_predictor(landmarks)(face, detector(face, 1)[0])
    points = np.array([(p.x, p.y) for p in shape.parts()])

    regions = face.copy()
    for part in (slice(36, 42), slice(42, 48), slice(60, 68)):
        hull = cv2.convexHull(points[part].astype(np.int32))
        cv2.polylines(regions, [hull], True, (255, 220, 0), 2)
    marked = face.copy()
    for x, y in points:
        cv2.circle(marked, (int(x), int(y)), 2, (0, 255, 120), -1)
    eyes = convex_mask(face.shape[:2], points[36:42]) | convex_mask(face.shape[:2], points[42:48])
    energy = laws_energy(face)[0]

    panels = [
        ("1. Input photo", photo, None),
        ("2. MTCNN face crop", face, None),
        ("3. 68 dlib landmarks", marked, None),
        ("4. Eye and mouth regions", regions, None),
        ("5. Laws L5E5 energy", energy, "viridis"),
        ("6. Energy inside the eyes", np.ma.masked_where(~eyes, energy), "viridis"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(9, 6.4), layout="constrained")
    for axis, (title, image, cmap) in zip(axes.flat, panels, strict=True):
        axis.imshow(image, cmap=cmap, vmax=np.percentile(energy, 99) if cmap else None)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.savefig(IMAGES / "preprocessing_steps.png", dpi=140)
    plt.close(figure)


def terminal_image(command: list[str], shown_as: str, path: Path, keep: int = 60) -> None:
    """Run ``command`` and draw its real output as a terminal window."""
    run = subprocess.run(command, cwd=REPO, capture_output=True, text=True, check=True)
    lines = [f"$ {shown_as}", *run.stdout.rstrip().splitlines()[:keep]]
    font = ImageFont.truetype(
        font_manager.findfont("DejaVu Sans Mono", fallback_to_default=False), 15
    )
    width = int(max(font.getlength(line) for line in lines)) + 32
    image = Image.new("RGB", (width, 20 * len(lines) + 28), "#1a1a19")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text(
            (16, 14 + 20 * index), line, font=font, fill="#7fd07f" if not index else "#eeeeee"
        )
    image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landmarks", required=True)
    args = parser.parse_args()
    IMAGES.mkdir(parents=True, exist_ok=True)
    preprocessing_figure(args.landmarks)
    terminal_image(
        [sys.executable, "-m", "deepfake_detection", "--help"],
        "dfd --help",
        IMAGES / "cli_help.png",
    )
    terminal_image(
        [sys.executable, "scripts/audit_legacy_results.py"],
        "python scripts/audit_legacy_results.py",
        IMAGES / "audit_output.png",
        keep=7,
    )


if __name__ == "__main__":
    main()
