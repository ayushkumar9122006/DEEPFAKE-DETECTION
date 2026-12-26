"""Turn a video into frame features with a trained encoder."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from deepfake_detection.datasets.dataset import build_transform
from deepfake_detection.inference.authenticator import VideoFeatures
from deepfake_detection.preprocessing.faces import FaceDetector, crop_face
from deepfake_detection.preprocessing.video_reader import iter_frames
from deepfake_detection.utils.config import Config


def file_digest(path: str | Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class VideoFeatureExtractor:
    def __init__(
        self,
        model: nn.Module,
        config: Config,
        detector: FaceDetector,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.config = config
        self.detector = detector
        self.device = torch.device(device)
        self.transform = build_transform(False, config.model.image_size)

    @torch.inference_mode()
    def _encode(self, faces: list[torch.Tensor]) -> np.ndarray:
        output = self.model(torch.stack(faces).to(self.device))
        return getattr(output, self.config.inference.feature).float().cpu().numpy()

    def __call__(self, path: str | Path, video_id: str | None = None) -> VideoFeatures:
        settings, crop = self.config.inference, self.config.preprocessing
        features, faces = [], []
        for _, frame in iter_frames(path, settings.max_frames):
            face = crop_face(frame, self.detector, crop.face_size, crop.crop_scale)
            if face is not None:
                faces.append(self.transform(Image.fromarray(face)))
            if len(faces) == settings.batch_size:
                features.append(self._encode(faces))
                faces = []
        if faces:
            features.append(self._encode(faces))
        stacked = np.concatenate(features) if features else np.empty((0, 0), dtype=np.float32)
        return VideoFeatures(video_id or Path(path).stem, stacked)
