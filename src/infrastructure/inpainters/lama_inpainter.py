import time
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image

from src.domain.entities import InpaintRequest, InpaintResult
from src.domain.interfaces import Inpainter

BIG_LAMA_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
)


def _pad_to_modulo(arr: np.ndarray, mod: int = 8) -> np.ndarray:
    h, w = arr.shape[:2]
    pad_h = (mod - h % mod) % mod
    pad_w = (mod - w % mod) % mod
    if pad_h == 0 and pad_w == 0:
        return arr
    if arr.ndim == 2:
        return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="symmetric")
    return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")


class LamaInpainter(Inpainter):
    """Deep learning baseline using pretrained LaMa (Suvorov et al., WACV 2022)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self._requested_device = device
        self._model = None
        self._torch = None
        self._device = None
        self._device_name = "cpu"

    @property
    def name(self) -> str:
        return "lama"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "torch is required for LamaInpainter. "
                "Install dependencies via: pip install -r requirements.txt"
            ) from exc

        device = (
            torch.device(self._requested_device)
            if self._requested_device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._torch = torch
        self._device = device
        self._device_name = str(device)

        hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
        hub_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = hub_dir / "big-lama.pt"
        if not ckpt_path.exists():
            torch.hub.download_url_to_file(BIG_LAMA_URL, str(ckpt_path), progress=True)

        jit_load = getattr(torch.jit, "load", None)
        if jit_load is None:
            from torch.jit._serialization import load as jit_load

        self._model = jit_load(str(ckpt_path), map_location=device).eval()

    def inpaint(self, request: InpaintRequest) -> InpaintResult:
        self._ensure_loaded()
        torch = self._torch
        h, w = request.image_rgb.shape[:2]

        img_pad = _pad_to_modulo(request.image_rgb, 8)
        mask_bin = (request.mask > 0).astype(np.uint8) * 255
        mask_pad = _pad_to_modulo(mask_bin, 8)

        img_t = (
            torch.from_numpy(img_pad).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ).to(self._device)
        mask_t = (
            (torch.from_numpy(mask_pad).unsqueeze(0).unsqueeze(0).float() > 0).float()
        ).to(self._device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_t = self._model(img_t, mask_t)
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        out_np = out_t[0].permute(1, 2, 0).detach().cpu().numpy()
        out_rgb = np.clip(out_np * 255.0, 0, 255).astype(np.uint8)[:h, :w, :]

        return InpaintResult(
            method_name=self.name,
            output_rgb=out_rgb,
            runtime_sec=elapsed,
            device=self._device_name,
        )
