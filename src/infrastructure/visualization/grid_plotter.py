from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_masked_input(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Visualize masked input by painting the hole region white."""
    vis = image_rgb.copy()
    vis[mask > 0] = 255
    return vis


def _extract_boundary_zoom(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    crop_size: int = 96,
) -> np.ndarray:
    """Extract a zoomed crop centered on the top-left corner of the mask boundary."""
    x1, y1, _, _ = bbox
    h, w = img.shape[:2]
    half = crop_size // 2
    cy = max(half, min(h - half, y1))
    cx = max(half, min(w - half, x1))
    return img[cy - half : cy + half, cx - half : cx + half]


def save_comparison_grid(
    out_path: Path,
    image_rgb: np.ndarray,
    mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
    outputs: Dict[str, np.ndarray],
    title: str = "",
) -> None:
    """Save a 2-row grid: full comparison (row 1) and mask-boundary zoom (row 2)."""
    masked_vis = make_masked_input(image_rgb, mask)
    columns = [("Input (Masked)", masked_vis)]
    for name, img in outputs.items():
        columns.append((name, img))
    columns.append(("Ground Truth", image_rgb))

    n_cols = len(columns)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.4))
    for col_idx, (col_title, col_img) in enumerate(columns):
        axes[0, col_idx].imshow(col_img)
        axes[0, col_idx].set_title(col_title, fontsize=10)
        axes[0, col_idx].axis("off")

        zoom = _extract_boundary_zoom(col_img, bbox)
        axes[1, col_idx].imshow(zoom)
        axes[1, col_idx].set_title(f"{col_title} (Zoom)", fontsize=9)
        axes[1, col_idx].axis("off")

    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_ablation_plot(df_ablation: pd.DataFrame, out_path: Path) -> None:
    """Plot Patch-Based SSD ablation metrics (PSNR, SSIM, LPIPS, Runtime) vs patch_size."""
    grouped = df_ablation.groupby("patch_size", as_index=False).mean(numeric_only=True)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    specs = [
        ("psnr_mask", "PSNR Mask (dB) ↑", "tab:blue"),
        ("ssim_mask", "SSIM Mask ↑", "tab:green"),
        ("lpips_mask", "LPIPS Mask ↓", "tab:orange"),
        ("runtime_sec", "Runtime (s) ↓", "tab:red"),
    ]
    for ax, (col, ylabel, color) in zip(axes, specs):
        ax.plot(grouped["patch_size"], grouped[col], marker="o", color=color, linewidth=2)
        ax.set_xlabel("patch_size")
        ax.set_ylabel(ylabel)
        ax.set_xticks(grouped["patch_size"])
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Ablation Study: Patch-Based SSD (Mask 25%)", fontsize=12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
