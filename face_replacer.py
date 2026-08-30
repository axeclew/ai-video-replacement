from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceReplacer:
    """
    High-quality face swap using InsightFace detection + inswapper ONNX model.
    Preserves head pose and expression from the source frame.
    """

    def __init__(self, model_name: str = "buffalo_l", inswapper_path: str | Path | None = None, device: str = "cpu"):
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))

        self.swapper = None
        if inswapper_path and Path(inswapper_path).exists():
            import insightface.model_zoo as model_zoo

            self.swapper = model_zoo.get_model(str(inswapper_path), providers=providers)

        self._source_face = None

    def set_reference_identity(self, reference_rgb: np.ndarray) -> None:
        faces = self.app.get(reference_rgb)
        if not faces:
            raise ValueError("No face detected in reference image. Use a clear frontal photo.")
        self._source_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def swap(self, frame_rgb: np.ndarray) -> np.ndarray:
        if self._source_face is None:
            raise RuntimeError("Reference identity not set. Call set_reference_identity() first.")
        if self.swapper is None:
            return frame_rgb

        faces = self.app.get(frame_rgb)
        if not faces:
            return frame_rgb

        result = frame_rgb.copy()
        for face in sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True):
            result = self.swapper.get(result, face, self._source_face, paste_back=True)
        return result

    @staticmethod
    def face_mask_from_landmarks(frame_shape: tuple[int, int, int], kps: np.ndarray, expand: float = 1.35) -> np.ndarray:
        """Build elliptical face mask from 5-point keypoints for blending."""
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if kps is None or len(kps) < 5:
            return mask
        center = kps[2]  # nose
        eye_dist = np.linalg.norm(kps[0] - kps[1])
        axes = (int(eye_dist * expand), int(eye_dist * 1.6))
        cv2.ellipse(mask, (int(center[0]), int(center[1])), axes, 0, 0, 360, 255, -1)
        return mask
