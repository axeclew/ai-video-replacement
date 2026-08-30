from __future__ import annotations

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class FrameTracking:
    pose_landmarks: np.ndarray | None  # (33, 3) normalized x,y,visibility
    face_landmarks: np.ndarray | None  # (478, 3) normalized
    pose_world: np.ndarray | None  # (33, 3) metric-ish 3D for motion fidelity
    image_height: int
    image_width: int

    def pose_pixels(self) -> np.ndarray | None:
        if self.pose_landmarks is None:
            return None
        pts = self.pose_landmarks.copy()
        pts[:, 0] *= self.image_width
        pts[:, 1] *= self.image_height
        return pts

    def face_pixels(self) -> np.ndarray | None:
        if self.face_landmarks is None:
            return None
        pts = self.face_landmarks.copy()
        pts[:, 0] *= self.image_width
        pts[:, 1] *= self.image_height
        return pts

    def person_bbox(self, margin: float = 0.08) -> tuple[int, int, int, int] | None:
        pts = self.pose_pixels()
        if pts is None:
            return None
        visible = pts[:, 2] > 0.5
        if not np.any(visible):
            return None
        xs = pts[visible, 0]
        ys = pts[visible, 1]
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        w, h = self.image_width, self.image_height
        pad_x = (x2 - x1) * margin
        pad_y = (y2 - y1) * margin
        return (
            max(0, int(x1 - pad_x)),
            max(0, int(y1 - pad_y)),
            min(w, int(x2 + pad_x)),
            min(h, int(y2 + pad_y)),
        )

    def draw_pose_skeleton(self, canvas: np.ndarray) -> np.ndarray:
        """Render OpenPose-style skeleton for ControlNet guidance."""
        out = canvas.copy()
        pts = self.pose_pixels()
        if pts is None:
            return out

        connections = list(mp.solutions.pose.POSE_CONNECTIONS)
        for i, j in connections:
            if pts[i, 2] < 0.5 or pts[j, 2] < 0.5:
                continue
            p1 = (int(pts[i, 0]), int(pts[i, 1]))
            p2 = (int(pts[j, 0]), int(pts[j, 1]))
            cv2.line(out, p1, p2, (255, 255, 255), 3, cv2.LINE_AA)
        for idx in range(len(pts)):
            if pts[idx, 2] < 0.5:
                continue
            cv2.circle(out, (int(pts[idx, 0]), int(pts[idx, 1])), 4, (255, 255, 255), -1, cv2.LINE_AA)
        return out


class PoseTracker:
    """MediaPipe Holistic tracking for accurate pose + face landmarks."""

    def __init__(self):
        self._holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
        )

    def track(self, frame_rgb: np.ndarray) -> FrameTracking:
        h, w = frame_rgb.shape[:2]
        results = self._holistic.process(frame_rgb)

        pose = None
        if results.pose_landmarks:
            pose = np.array(
                [[lm.x, lm.y, lm.visibility] for lm in results.pose_landmarks.landmark],
                dtype=np.float32,
            )

        face = None
        if results.face_landmarks:
            face = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark],
                dtype=np.float32,
            )

        pose_world = None
        if results.pose_world_landmarks:
            pose_world = np.array(
                [[lm.x, lm.y, lm.z] for lm in results.pose_world_landmarks.landmark],
                dtype=np.float32,
            )

        return FrameTracking(
            pose_landmarks=pose,
            face_landmarks=face,
            pose_world=pose_world,
            image_height=h,
            image_width=w,
        )

    def close(self) -> None:
        self._holistic.close()
