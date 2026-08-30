#!/usr/bin/env python3
"""CLI for AI Video Person Replacement."""

from __future__ import annotations

import argparse
from pathlib import Path

from ai_video_replace.config import AppConfig
from ai_video_replace.pipeline import VideoReplacementPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replace people in videos with AI-generated identities.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_video", type=Path, help="Source video path")
    parser.add_argument("reference_image", type=Path, help="Photo of the target AI person")
    parser.add_argument("-o", "--output", type=Path, default=Path("output/replaced.mp4"), help="Output video path")
    parser.add_argument(
        "-m",
        "--mode",
        choices=["fast", "balanced", "quality"],
        default="balanced",
        help="fast=face swap only; balanced/quality=face+pose-guided body inpainting",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        default="a photorealistic young adult person",
        help="Appearance description for body generation",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed base for diffusion")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = AppConfig.load(args.config)
    pipeline = VideoReplacementPipeline(config)

    print(f"Device: {pipeline.device}")
    print(f"Mode: {args.mode}")
    print(f"Input: {args.input_video}")
    print(f"Reference: {args.reference_image}")

    result = pipeline.process(
        input_video=args.input_video,
        reference_image=args.reference_image,
        output_video=args.output,
        mode=args.mode,
        appearance_prompt=args.prompt,
        seed=args.seed,
    )

    print(f"Done — wrote {result.frames_processed} frames to {result.output_path}")


if __name__ == "__main__":
    main()
