from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ai_video_replace.config import AppConfig, ModeConfig
from ai_video_replace.detection.pose_tracker import PoseTracker
from ai_video_replace.detection.segmenter import PersonSegmenter
from ai_video_replace.replacement.body_replacer import BodyReplacer
from ai_video_replace.replacement.face_replacer import FaceReplacer
from ai_video_replace.utils.temporal import ExponentialSmoother, KeypointSmoother, blend_frames, feather_mask
from ai_video_replace.utils.video_io import VideoReader, mux_audio, resize_frame, write_video


@dataclass
class PipelineResult:
    output_path: Path
    frames_processed: int
    mode: str


class VideoReplacementPipeline:
    """End-to-end pipeline: track pose → segment person → replace identity → output video."""

    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig.load()
        self.device = self.config.resolve_device()

    def process(
        self,
        input_video: str | Path,
        reference_image: str | Path,
        output_video: str | Path,
        mode: str = "balanced",
        appearance_prompt: str = "a photorealistic young adult person",
        seed: int = 42,
    ) -> PipelineResult:
        mode_cfg = self.config.resolve_mode(mode)
        proc = self.config.processing

        reference_rgb = self._load_rgb(reference_image)
        input_video = Path(input_video)
        output_video = Path(output_video)
        silent_output = output_video.with_name(output_video.stem + "_silent.mp4")

        inswapper_path = self._resolve_inswapper_path()

        pose_tracker = PoseTracker()
        segmenter = PersonSegmenter()
        face_replacer = FaceReplacer(
            model_name=self.config.models.get("insightface_name", "buffalo_l"),
            inswapper_path=inswapper_path,
            device=self.device if self.device == "cuda" else "cpu",
        )
        face_replacer.set_reference_identity(reference_rgb)

        body_replacer = None
        if mode_cfg.body_inpaint:
            body_replacer = BodyReplacer(
                device=self.device,
                sd_model=self.config.models.get("sd_inpaint", "runwayml/stable-diffusion-inpainting"),
                controlnet_model=self.config.models.get(
                    "controlnet_openpose", "lllyasviel/control_v11p_sd15_openpose"
                ),
                ip_adapter_repo=self.config.models.get("ip_adapter", "h94/IP-Adapter"),
            )
            body_replacer.set_reference_identity(reference_rgb)

        keypoint_smoother = KeypointSmoother(alpha=proc.keypoint_smooth_alpha)
        mask_smoother = ExponentialSmoother(alpha=proc.mask_smooth_alpha)

        pos_prompt, neg_prompt = BodyReplacer.default_prompts(appearance_prompt)
        if appearance_prompt not in pos_prompt:
            pos_prompt = f"{appearance_prompt}, {pos_prompt}"

        processed_frames: list[np.ndarray] = []
        fps = 30.0

        with VideoReader(input_video) as reader:
            fps = reader.meta.fps
            frames = list(reader.read_frames())

        for idx, frame in enumerate(tqdm(frames, desc="Replacing people")):
            frame, _scale = resize_frame(frame, proc.max_resolution)
            tracking = pose_tracker.track(frame)

            if mode_cfg.temporal_smooth and tracking.pose_landmarks is not None:
                tracking.pose_landmarks = keypoint_smoother.update(tracking.pose_landmarks)

            bbox = tracking.person_bbox(margin=proc.face_blend_margin)
            mask = segmenter.segment(frame, bbox=bbox)
            if tracking.pose_pixels() is not None:
                mask = segmenter.refine_with_pose(mask, tracking.pose_pixels())

            if mode_cfg.temporal_smooth:
                mask = mask_smoother.update(mask)
            mask = feather_mask(mask, proc.mask_feather)

            working = frame.copy()

            if mode_cfg.body_inpaint and body_replacer is not None and np.any(mask > 32):
                pose_canvas = tracking.draw_pose_skeleton(np.zeros_like(frame))
                working = body_replacer.inpaint(
                    frame_rgb=frame,
                    mask=mask,
                    pose_canvas=pose_canvas,
                    prompt=pos_prompt,
                    negative_prompt=neg_prompt,
                    steps=mode_cfg.diffusion_steps,
                    seed=seed + idx,
                )

            if mode_cfg.face_swap:
                swapped = face_replacer.swap(working)
                if mode_cfg.body_inpaint:
                    # Blend face swap where mask is strong (upper body emphasis)
                    face_region = mask.copy()
                    h = face_region.shape[0]
                    face_region[int(h * 0.45) :, :] = (face_region[int(h * 0.45) :, :] * 0.35).astype(np.uint8)
                    working = blend_frames(working, swapped, face_region)
                else:
                    # Fast mode: blend swapped face region only
                    import cv2

                    diff = cv2.absdiff(working, swapped)
                    gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
                    _, face_region = cv2.threshold(gray, 8, 255, cv2.THRESH_BINARY)
                    face_region = feather_mask(face_region, max(5, proc.mask_feather // 2))
                    working = blend_frames(working, swapped, face_region)

            final = blend_frames(frame, working, mask) if mode_cfg.body_inpaint else working
            processed_frames.append(final)

        pose_tracker.close()

        write_video(processed_frames, silent_output, fps=fps, codec=self.config.output.get("codec", "mp4v"))

        if self.config.output.get("preserve_audio", True):
            mux_audio(input_video, silent_output, output_video)
            silent_output.unlink(missing_ok=True)
        else:
            silent_output.rename(output_video)

        return PipelineResult(output_path=output_video, frames_processed=len(processed_frames), mode=mode)

    @staticmethod
    def _load_rgb(path: str | Path) -> np.ndarray:
        import cv2

        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"Cannot read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _resolve_inswapper_path(self) -> Path | None:
        models_dir = Path(__file__).resolve().parents[1] / "models"
        candidate = models_dir / "inswapper_128.onnx"
        if candidate.exists():
            return candidate
        home = Path.home() / ".insightface" / "models" / "inswapper_128.onnx"
        return home if home.exists() else candidate
