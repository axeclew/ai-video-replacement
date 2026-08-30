from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProcessingConfig:
    max_resolution: int = 1280
    mask_feather: int = 15
    keypoint_smooth_alpha: float = 0.65
    mask_smooth_alpha: float = 0.55
    face_blend_margin: float = 0.15
    batch_size: int = 1


@dataclass
class ModeConfig:
    face_swap: bool = True
    body_inpaint: bool = False
    diffusion_steps: int = 20
    temporal_smooth: bool = True
    use_sdxl: bool = False


@dataclass
class AppConfig:
    device: str = "auto"
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    modes: dict[str, ModeConfig] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        config_path = path or Path(__file__).resolve().parents[1] / "config" / "default.yaml"
        raw: dict[str, Any] = {}
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        modes: dict[str, ModeConfig] = {}
        for name, mode_raw in (raw.get("modes") or {}).items():
            modes[name] = ModeConfig(**mode_raw)

        proc_raw = raw.get("processing") or {}
        return cls(
            device=raw.get("device", "auto"),
            processing=ProcessingConfig(**proc_raw),
            modes=modes,
            models=raw.get("models") or {},
            output=raw.get("output") or {},
        )

    def resolve_mode(self, mode_name: str) -> ModeConfig:
        if mode_name not in self.modes:
            raise ValueError(f"Unknown mode '{mode_name}'. Choose from: {list(self.modes)}")
        return self.modes[mode_name]

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"
