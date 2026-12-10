import time
import cv2
import numpy as np

from src.domain.entities import InpaintRequest, InpaintResult
from src.domain.interfaces import Inpainter


class TeleaInpainter(Inpainter):
    """Classical baseline using OpenCV's Fast Marching Method (Telea, 2004)."""

    def __init__(self, default_radius: int = 3) -> None:
        self._default_radius = default_radius

    @property
    def name(self) -> str:
        return "telea"

    def inpaint(self, request: InpaintRequest) -> InpaintResult:
        radius = int(request.params.get("radius", self._default_radius))
        if radius < 1:
            raise ValueError(f"Telea radius must be >= 1, got {radius}")

        mask_u8 = (request.mask > 0).astype(np.uint8) * 255
        bgr = cv2.cvtColor(request.image_rgb, cv2.COLOR_RGB2BGR)

        t0 = time.perf_counter()
        out_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
        elapsed = time.perf_counter() - t0

        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        return InpaintResult(
            method_name=self.name,
            output_rgb=out_rgb,
            runtime_sec=elapsed,
            device="cpu",
        )
