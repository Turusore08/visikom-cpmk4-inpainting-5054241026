import time
from typing import Optional
import numpy as np
from PIL import Image

from src.domain.entities import InpaintRequest, InpaintResult
from src.domain.interfaces import Inpainter


class LamaInpainter(Inpainter):
    """Deep learning baseline using pretrained LaMa (Suvorov et al., WACV 2022)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self._requested_device = device
        self._model = None
        self._device_name = "cpu"

    @property
    def name(self) -> str:
        return "lama"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from simple_lama_inpainting import SimpleLama
        except ImportError as exc:
            raise ImportError(
                "simple-lama-inpainting and torch are required for LamaInpainter. "
                "Install dependencies via: pip install -r requirements.txt"
            ) from exc

        if self._requested_device is not None:
            device = torch.device(self._requested_device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._device_name = str(device)
        self._model = SimpleLama(device=device)

    def inpaint(self, request: InpaintRequest) -> InpaintResult:
        self._ensure_loaded()
        img_pil = Image.fromarray(request.image_rgb)
        mask_u8 = (request.mask > 0).astype(np.uint8) * 255
        mask_pil = Image.fromarray(mask_u8, mode="L")

        t0 = time.perf_counter()
        out_pil = self._model(img_pil, mask_pil)
        elapsed = time.perf_counter() - t0

        out_rgb = np.array(out_pil.convert("RGB"), dtype=np.uint8)
        # SimpleLama may pad internally; crop back to original shape if needed
        h, w = request.image_rgb.shape[:2]
        out_rgb = out_rgb[:h, :w, :]

        return InpaintResult(
            method_name=self.name,
            output_rgb=out_rgb,
            runtime_sec=elapsed,
            device=self._device_name,
        )
