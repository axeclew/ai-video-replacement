# AI Video Person Replacement

End-to-end software to **replace people in videos with AI-generated identities** while preserving natural motion, pose, and expressions.

Uses a multi-stage pipeline:

1. **Pose tracking** — MediaPipe Holistic tracks 33 body keypoints + 478 face landmarks per frame for accurate movement
2. **Person segmentation** — U²-Net (via rembg) isolates the person from the background
3. **Temporal smoothing** — exponential smoothing on keypoints and masks reduces flicker between frames
4. **Face replacement** — InsightFace + inswapper ONNX for photorealistic face swap that follows head pose and expression
5. **Body replacement** — Stable Diffusion inpainting + OpenPose ControlNet + IP-Adapter keeps body pose while changing appearance
6. **Audio preservation** — original audio track muxed back via ffmpeg

## Requirements

- Python 3.10+
- **GPU strongly recommended** for `balanced` / `quality` modes (NVIDIA CUDA or Apple MPS)
- ffmpeg (for audio muxing): `brew install ffmpeg`
- ~8 GB disk for models; ~8–12 GB VRAM for full body mode

## Quick start

```bash
chmod +x setup.sh
./setup.sh
```

Or manually:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py
```

## Usage

### CLI

```bash
python main.py input_video.mp4 reference_person.jpg -o output/replaced.mp4 -m balanced
```

**Modes**

| Mode       | Face swap | Body inpainting | Speed   | Realism |
|-----------|-----------|-----------------|---------|---------|
| `fast`    | ✅        | ❌              | Fast    | Good face |
| `balanced`| ✅        | ✅ (20 steps)   | Medium  | High    |
| `quality` | ✅        | ✅ (30 steps)   | Slower  | Highest |

**Options**

```bash
python main.py --help

  -m, --mode {fast,balanced,quality}
  -p, --prompt "a photorealistic person with short dark hair"
  --seed 42
  -o output/replaced.mp4
```

### Web UI

```bash
python app.py
```

Open http://localhost:7860 — upload a video and reference photo, pick a mode, and run.

## Tips for realistic results

- **Reference photo**: clear, front-facing, good lighting, single person, high resolution
- **Source video**: person visible, minimal motion blur, avoid heavy occlusions
- **Prompt**: describe the target appearance (hair, clothing style, age) to guide body inpainting
- **Resolution**: default max 1280px longest edge; lower for speed, raise in `config/default.yaml`
- **First run**: diffusion models download from Hugging Face (~4 GB)

## Project structure

```
ai_video_replace/
  config.py           # Configuration loader
  pipeline.py         # Main orchestration
  detection/          # Pose tracking + segmentation
  replacement/        # Face swap + diffusion body inpainting
  utils/              # Video I/O, temporal smoothing
main.py               # CLI entry point
app.py                # Gradio web UI
scripts/download_models.py
config/default.yaml
```

## Ethics & legal notice

This tool performs synthetic media generation (deepfake-style replacement). Use only:

- With **consent** from people appearing in source/reference media
- For **lawful** purposes (filmmaking, privacy protection, creative work you own)
- With clear **disclosure** when sharing synthetic media

Do not use to impersonate, deceive, or harm others.

## License

MIT — see repository for details.
