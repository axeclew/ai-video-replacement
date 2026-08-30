from __future__ import annotations

import torch
import numpy as np
from PIL import Image


class BodyReplacer:
    """
    Pose-guided diffusion inpainting to replace full body appearance
    while preserving motion via OpenPose ControlNet.
    """

    def __init__(
        self,
        device: str = "cuda",
        sd_model: str = "runwayml/stable-diffusion-inpainting",
        controlnet_model: str = "lllyasviel/control_v11p_sd15_openpose",
        ip_adapter_repo: str = "h94/IP-Adapter",
    ):
        self.device = device
        self._pipe = None
        self._sd_model = sd_model
        self._controlnet_model = controlnet_model
        self._ip_adapter_repo = ip_adapter_repo
        self._reference_embeds = None
        self._reference_image = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline
        from transformers import CLIPVisionModelWithProjection

        controlnet = ControlNetModel.from_pretrained(
            self._controlnet_model,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
        )
        self._pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            self._sd_model,
            controlnet=controlnet,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            safety_checker=None,
        )

        try:
            self._pipe.load_ip_adapter(
                self._ip_adapter_repo,
                subfolder="models",
                weight_name="ip-adapter_sd15.bin",
            )
            image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                self._ip_adapter_repo,
                subfolder="models/image_encoder",
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            )
            self._pipe.image_encoder = image_encoder
            self._ip_adapter_enabled = True
        except Exception:
            self._ip_adapter_enabled = False

        if self.device == "cuda":
            self._pipe.enable_model_cpu_offload()
        else:
            self._pipe.to(self.device)

    def set_reference_identity(self, reference_rgb: np.ndarray) -> None:
        self._ensure_loaded()
        self._reference_image = Image.fromarray(reference_rgb)
        if self._ip_adapter_enabled:
            self._pipe.set_ip_adapter_scale(0.75)

    def inpaint(
        self,
        frame_rgb: np.ndarray,
        mask: np.ndarray,
        pose_canvas: np.ndarray,
        prompt: str,
        negative_prompt: str,
        steps: int = 20,
        guidance_scale: float = 7.5,
        seed: int | None = None,
    ) -> np.ndarray:
        self._ensure_loaded()

        image = Image.fromarray(frame_rgb)
        mask_pil = Image.fromarray(mask).convert("L")
        control = Image.fromarray(pose_canvas)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        kwargs: dict = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": image,
            "mask_image": mask_pil,
            "control_image": control,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
        }

        if self._ip_adapter_enabled and self._reference_image is not None:
            kwargs["ip_adapter_image"] = self._reference_image

        result = self._pipe(**kwargs).images[0]
        return np.array(result)

    @staticmethod
    def default_prompts(appearance_hint: str = "a photorealistic person") -> tuple[str, str]:
        positive = (
            f"{appearance_hint}, natural skin texture, realistic lighting, "
            "sharp details, cinematic quality, consistent anatomy, full body"
        )
        negative = (
            "blurry, deformed, disfigured, bad anatomy, extra limbs, "
            "cartoon, painting, low quality, watermark, text, duplicate face"
        )
        return positive, negative
