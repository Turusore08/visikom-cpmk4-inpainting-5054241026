from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np


@dataclass(frozen=True)
class ImageSample:
    """Represents a loaded image sample from the dataset."""

    name: str
    path: Path
    image_rgb: np.ndarray  # uint8, shape (H, W, 3)


@dataclass(frozen=True)
class MaskSpec:
    """Represents a generated or loaded binary mask (255 = hole, 0 = known)."""

    mask: np.ndarray  # uint8, shape (H, W), values in {0, 255}
    ratio: float
    seed: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


@dataclass(frozen=True)
class InpaintRequest:
    """Input payload for an inpainting algorithm."""

    image_rgb: np.ndarray  # uint8, shape (H, W, 3)
    mask: np.ndarray  # uint8, shape (H, W), 255 = missing region
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InpaintResult:
    """Output payload produced by an inpainting algorithm."""

    method_name: str
    output_rgb: np.ndarray  # uint8, shape (H, W, 3)
    runtime_sec: float
    device: str


@dataclass(frozen=True)
class MetricScore:
    """Quantitative evaluation metrics for a single inpainting result."""

    psnr_full: float
    ssim_full: float
    lpips_full: float
    psnr_mask: float
    ssim_mask: float
    lpips_mask: float


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration for reproducible benchmark execution."""

    raw_dir: Path
    output_dir: Path
    max_side: int = 512
    mask_ratios: Tuple[float, ...] = (0.10, 0.25, 0.40)
    seeds: Tuple[int, ...] = (42, 123, 456, 789, 2026)
    ablation_patch_sizes: Tuple[int, ...] = (5, 9, 13, 17)
    default_patch_size: int = 9
    default_telea_radius: int = 3
