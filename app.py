#!/usr/bin/env python3
"""Gradio web UI for AI Video Person Replacement."""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr

from ai_video_replace.config import AppConfig
from ai_video_replace.pipeline import VideoReplacementPipeline


def run_replacement(
    video_file,
    reference_image,
    mode: str,
    prompt: str,
    seed: int,
    progress=gr.Progress(),
):
    if video_file is None:
        raise gr.Error("Upload a source video.")
    if reference_image is None:
        raise gr.Error("Upload a reference photo of the AI person.")

    config = AppConfig.load()
    pipeline = VideoReplacementPipeline(config)

    out_dir = Path(tempfile.mkdtemp(prefix="avr_"))
    output_path = out_dir / "replaced.mp4"

    progress(0, desc="Starting pipeline…")
    result = pipeline.process(
        input_video=video_file,
        reference_image=reference_image,
        output_video=output_path,
        mode=mode,
        appearance_prompt=prompt,
        seed=int(seed),
    )
    progress(1.0, desc="Complete")
    return str(result.output_path), f"Processed {result.frames_processed} frames on {pipeline.device} ({mode} mode)."


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AI Video Person Replacement", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # AI Video Person Replacement
            Replace people in your videos with an AI identity while preserving motion and pose.

            **Tips for best results**
            - Use a clear, well-lit reference photo (frontal face, neutral expression)
            - Source video should show the person clearly with minimal occlusion
            - `balanced` mode: face swap + pose-guided body inpainting (GPU recommended)
            - `fast` mode: face swap only — quick preview
            - `quality` mode: higher diffusion steps for sharper output
            """
        )

        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Source video")
                ref_input = gr.Image(type="filepath", label="Reference AI person photo")
                mode = gr.Radio(
                    choices=["fast", "balanced", "quality"],
                    value="balanced",
                    label="Quality mode",
                )
                prompt = gr.Textbox(
                    label="Appearance prompt",
                    value="a photorealistic young adult person with natural skin",
                    lines=2,
                )
                seed = gr.Number(label="Seed", value=42, precision=0)
                run_btn = gr.Button("Replace person", variant="primary")

            with gr.Column():
                video_output = gr.Video(label="Output video")
                status = gr.Textbox(label="Status", interactive=False)

        run_btn.click(
            fn=run_replacement,
            inputs=[video_input, ref_input, mode, prompt, seed],
            outputs=[video_output, status],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
