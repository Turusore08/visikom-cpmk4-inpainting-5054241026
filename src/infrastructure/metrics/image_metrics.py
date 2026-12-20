import math
from typing import Optional
import cv2
import numpy as np

from src.domain.entities import MetricScore
from src.domain.interfaces import MetricEvaluator


def compute_psnr_region(gt: np.ndarray, pred: np.ndarray, mask_bool: Optional[np.ndarray] = None) -> float:
    """Compute PSNR (dB) on full image or masked region."""
    gt_f = gt.astype(np.float64)
    pred_f = pred.astype(np.float64)
    if mask_bool is not None:
        if not np.any(mask_bool):
            return 100.0
        diff = gt_f[mask_bool] - pred_f[mask_bool]
    else:
        diff = gt_f - pred_f
    mse = float(np.mean(diff ** 2))
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10((255.0 ** 2) / mse)


class ImageMetricEvaluator(MetricEvaluator):
    """Computes PSNR, SSIM, and LPIPS on full image and masked region."""

    def __init__(self, device: Optional[str] = None) -> None:
        self._requested_device = device
        self._lpips_fn = None
        self._torch = None
        self._device = None

    def _ensure_lpips(self) -> None:
        if self._lpips_fn is not None:
            return
        try:
            import torch
            import lpips
        except ImportError as exc:
            raise ImportError(
                "torch and lpips are required for ImageMetricEvaluator. "
                "Install dependencies via: pip install -r requirements.txt"
            ) from exc

        dev = (
            torch.device(self._requested_device)
            if self._requested_device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._torch = torch
        self._device = dev

        # PyTorch >= 2.6 defaults torch.load(..., weights_only=True), which fails on
        # lpips's legacy pre-1.6 checkpoint file. Scope the fallback strictly to LPIPS init.
        import inspect

        orig_load = torch.load
        if "weights_only" in inspect.signature(orig_load).parameters:
            def _compat_load(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return orig_load(*args, **kwargs)

            torch.load = _compat_load
        try:
            self._lpips_fn = lpips.LPIPS(net="alex").to(dev).eval()
        finally:
            torch.load = orig_load

    def _compute_lpips(self, gt_rgb: np.ndarray, pred_rgb: np.ndarray) -> float:
        self._ensure_lpips()
        h, w = gt_rgb.shape[:2]
        # Ensure minimum 64x64 spatial size for AlexNet LPIPS
        if min(h, w) < 64:
            scale = 64.0 / min(h, w)
            nh, nw = max(64, int(round(h * scale))), max(64, int(round(w * scale)))
            gt_rgb = cv2.resize(gt_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
            pred_rgb = cv2.resize(pred_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)

        gt_t = (
            self._torch.from_numpy(gt_rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        ).to(self._device)
        pred_t = (
            self._torch.from_numpy(pred_rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        ).to(self._device)

        with self._torch.no_grad():
            val = self._lpips_fn(gt_t, pred_t)
        return float(val.item())

    def evaluate(
        self,
        ground_truth_rgb: np.ndarray,
        predicted_rgb: np.ndarray,
        mask: np.ndarray,
    ) -> MetricScore:
        from skimage.metrics import structural_similarity as ssim

        mask_bool = mask > 0

        # PSNR
        psnr_full = compute_psnr_region(ground_truth_rgb, predicted_rgb, None)
        psnr_mask = compute_psnr_region(ground_truth_rgb, predicted_rgb, mask_bool)

        # SSIM (full & masked region average from SSIM map)
        ssim_full, ssim_map = ssim(
            ground_truth_rgb,
            predicted_rgb,
            channel_axis=2,
            data_range=255,
            full=True,
        )
        if np.any(mask_bool):
            ssim_mask = float(np.mean(ssim_map[mask_bool]))
        else:
            ssim_mask = float(ssim_full)

        # LPIPS (full & bounding-box crop of masked region)
        lpips_full = self._compute_lpips(ground_truth_rgb, predicted_rgb)
        if np.any(mask_bool):
            ys, xs = np.nonzero(mask_bool)
            y1, y2 = int(ys.min()), int(ys.max()) + 1
            x1, x2 = int(xs.min()), int(xs.max()) + 1
            lpips_mask = self._compute_lpips(
                ground_truth_rgb[y1:y2, x1:x2],
                predicted_rgb[y1:y2, x1:x2],
            )
        else:
            lpips_mask = lpips_full

        return MetricScore(
            psnr_full=float(psnr_full),
            ssim_full=float(ssim_full),
            lpips_full=float(lpips_full),
            psnr_mask=float(psnr_mask),
            ssim_mask=float(ssim_mask),
            lpips_mask=float(lpips_mask),
        )
