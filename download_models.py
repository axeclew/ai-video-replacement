#!/usr/bin/env python3
"""Download required model weights for AI Video Person Replacement."""

from __future__ import annotations

import urllib.request
from pathlib import Path


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  already exists: {dest}")
        return
    print(f"  downloading {url}")
    print(f"  -> {dest}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)

    print("Downloading inswapper face swap model…")
    download_file(
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        models_dir / "inswapper_128.onnx",
    )

    print("\nPre-downloading InsightFace buffalo_l (face detection/embedding)…")
    try:
        from insightface.app import FaceAnalysis

        app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1)
        print("  buffalo_l ready")
    except Exception as exc:
        print(f"  warning: {exc}")

    print("\nPre-downloading diffusion models (may take several minutes)…")
    try:
        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32

        ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_openpose", torch_dtype=dtype)
        StableDiffusionControlNetInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            controlnet=ControlNetModel.from_pretrained(
                "lllyasviel/control_v11p_sd15_openpose", torch_dtype=dtype
            ),
            torch_dtype=dtype,
            safety_checker=None,
        )
        print("  Stable Diffusion + ControlNet ready")
    except Exception as exc:
        print(f"  diffusion models will download on first run: {exc}")

    print("\nAll done. Run:")
    print("  python main.py input.mp4 reference.jpg -o output.mp4")
    print("  python app.py   # web UI")


if __name__ == "__main__":
    main()
