from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from rembg import remove


class PersonSegmenter:
    """Remove background / isolate person using rembg (U²-Net)."""

    def __init__(self):
        self._session = None

    def segment(self, frame_rgb: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
        """
        Return a single-channel uint8 mask (255 = person).
        Optionally crops to bbox for speed, then pastes back.
        """
        h, w = frame_rgb.shape[:2]
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            crop = frame_rgb[y1:y2, x1:x2]
            crop_mask = self._segment_full(crop)
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = crop_mask
            return full_mask
        return self._segment_full(frame_rgb)

    def _segment_full(self, frame_rgb: np.ndarray) -> np.ndarray:
        pil = Image.fromarray(frame_rgb)
        out = remove(pil)
        alpha = np.array(out.split()[-1])
        return alpha

    @staticmethod
    def refine_with_pose(mask: np.ndarray, pose_pixels: np.ndarray | None) -> np.ndarray:
        """Expand mask slightly around visible pose joints for cleaner edges."""
        if pose_pixels is None:
            return mask
        refined = mask.copy()
        for x, y, vis in pose_pixels:
            if vis < 0.5:
                continue
            cv2.circle(refined, (int(x), int(y)), 18, 255, -1)
        refined = cv2.bitwise_and(refined, mask)
        return cv2.max(refined, mask)
