from __future__ import annotations

import cv2
import numpy as np


class ExponentialSmoother:
    """Exponential moving average for numpy arrays (masks, keypoints)."""

    def __init__(self, alpha: float = 0.6):
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, value: np.ndarray) -> np.ndarray:
        if self._state is None:
            self._state = value.astype(np.float32)
            return value
        self._state = self.alpha * value.astype(np.float32) + (1.0 - self.alpha) * self._state
        return self._state.astype(value.dtype)


class KeypointSmoother:
    """Per-keypoint EMA smoothing preserving visibility flags."""

    def __init__(self, alpha: float = 0.65):
        self.alpha = alpha
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def update(self, landmarks: np.ndarray | None) -> np.ndarray | None:
        if landmarks is None:
            return None
        pts = landmarks.astype(np.float32)
        if self._prev is None:
            self._prev = pts.copy()
            return landmarks
        self._prev = self.alpha * pts + (1.0 - self.alpha) * self._prev
        return self._prev.copy()


def feather_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    k = radius * 2 + 1
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
    return np.clip(blurred, 0, 255).astype(np.uint8)


def blend_frames(original: np.ndarray, replacement: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Alpha blend replacement over original using single-channel mask."""
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    out = replacement.astype(np.float32) * alpha + original.astype(np.float32) * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)
