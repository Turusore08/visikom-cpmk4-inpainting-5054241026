from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps

from src.domain.entities import ImageSample
from src.domain.interfaces import ImageRepository

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_resized_dims(height: int, width: int, max_side: int) -> Tuple[int, int]:
    """Compute (new_h, new_w) preserving aspect ratio and divisible by 8."""
    scale = max_side / max(height, width)
    if scale >= 1.0:
        new_h, new_w = height, width
    else:
        new_h = int(round(height * scale))
        new_w = int(round(width * scale))

    # Align to multiples of 8 for LaMa compatibility
    new_h = max(8, (new_h // 8) * 8)
    new_w = max(8, (new_w // 8) * 8)
    return new_h, new_w


def load_rgb_image(path: Path, max_side: int | None = 512) -> np.ndarray:
    """Load an image file as RGB uint8, respecting EXIF orientation."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(img, dtype=np.uint8)

    if max_side is not None:
        h, w = rgb.shape[:2]
        new_h, new_w = compute_resized_dims(h, w, max_side)
        if (new_h, new_w) != (h, w):
            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return rgb


def load_binary_mask(path: Path, target_shape: Tuple[int, int]) -> np.ndarray:
    """Load a mask image and threshold to {0, 255} matching (H, W)."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask file: {path}")
    h, w = target_shape
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.where(mask >= 128, 255, 0).astype(np.uint8)


class LocalImageRepository(ImageRepository):
    """Loads raw dataset images from a local directory without altering originals."""

    def __init__(self, raw_dir: Path) -> None:
        self._raw_dir = Path(raw_dir)

    def load_all(self, max_side: int = 512) -> List[ImageSample]:
        if not self._raw_dir.exists():
            raise FileNotFoundError(f"Raw image directory not found: {self._raw_dir}")

        paths = sorted(
            p for p in self._raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if not paths:
            raise ValueError(f"No valid images found in: {self._raw_dir}")

        return [
            ImageSample(name=p.stem, path=p, image_rgb=load_rgb_image(p, max_side=max_side))
            for p in paths
        ]
