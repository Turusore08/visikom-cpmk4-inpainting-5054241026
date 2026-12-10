import math
import numpy as np

from src.domain.entities import MaskSpec
from src.domain.interfaces import MaskGenerator


class SquareMaskGenerator(MaskGenerator):
    """Generates a deterministic square mask covering a target area ratio."""

    def __init__(self, edge_margin: int = 8) -> None:
        self._edge_margin = edge_margin

    def generate(self, height: int, width: int, ratio: float, seed: int) -> MaskSpec:
        if not (0.0 < ratio < 1.0):
            raise ValueError(f"Mask ratio must be in (0, 1), got {ratio}")

        target_area = ratio * height * width
        side = int(round(math.sqrt(target_area)))
        max_side = min(height, width) - 2 * self._edge_margin
        if max_side < 8:
            raise ValueError(f"Image too small ({width}x{height}) for margin {self._edge_margin}")
        side = max(8, min(side, max_side))

        rng = np.random.default_rng(seed)
        x_max = width - self._edge_margin - side
        y_max = height - self._edge_margin - side
        x1 = int(rng.integers(self._edge_margin, x_max + 1))
        y1 = int(rng.integers(self._edge_margin, y_max + 1))
        x2 = x1 + side
        y2 = y1 + side

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y1:y2, x1:x2] = 255
        actual_ratio = float(np.count_nonzero(mask)) / float(height * width)

        return MaskSpec(mask=mask, ratio=actual_ratio, seed=seed, bbox=(x1, y1, x2, y2))
