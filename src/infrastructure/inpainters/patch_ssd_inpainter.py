import time
import cv2
import numpy as np

from src.domain.entities import InpaintRequest, InpaintResult
from src.domain.interfaces import Inpainter


class PatchSsdInpainter(Inpainter):
    """Custom patch-based exemplar inpainting using SSD matching from boundary inward."""

    def __init__(self, default_patch_size: int = 9) -> None:
        self._default_patch_size = default_patch_size

    @property
    def name(self) -> str:
        return "patch_ssd"

    def inpaint(self, request: InpaintRequest) -> InpaintResult:
        patch_size = int(request.params.get("patch_size", self._default_patch_size))
        if patch_size < 3:
            raise ValueError(f"patch_size must be >= 3, got {patch_size}")
        if patch_size % 2 == 0:
            patch_size += 1

        half = patch_size // 2
        h, w = request.image_rgb.shape[:2]
        orig_hole = request.mask > 0

        t0 = time.perf_counter()

        # Nothing to fill if mask is empty
        if not np.any(orig_hole):
            return InpaintResult(
                method_name=self.name,
                output_rgb=request.image_rgb.copy(),
                runtime_sec=time.perf_counter() - t0,
                device="cpu",
            )

        # Pad working image and hole mask so edge patches never go out of bounds
        work = cv2.copyMakeBorder(
            request.image_rgb.astype(np.float32),
            half,
            half,
            half,
            half,
            borderType=cv2.BORDER_REFLECT_101,
        )
        hole = np.pad(orig_hole, pad_width=half, mode="constant", constant_values=False)
        known = np.pad(~orig_hole, pad_width=half, mode="constant", constant_values=False)

        # Precompute valid source top-left coordinates inside the original unpadded region:
        # a source patch is valid only if all p*p pixels in it were originally known.
        orig_known_u8 = (~orig_hole).astype(np.uint8)
        eroded = cv2.erode(
            orig_known_u8,
            np.ones((patch_size, patch_size), dtype=np.uint8),
            anchor=(0, 0),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_tl = eroded[: h - patch_size + 1, : w - patch_size + 1] > 0
        if not np.any(valid_tl):
            raise RuntimeError("No valid source patch exists outside the mask.")

        # Reference to the unpadded source region in `work` for matchTemplate
        source_region = work[half : half + h, half : half + w]
        kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
        kernel_patch = np.ones((patch_size, patch_size), dtype=np.float32)

        while np.any(hole):
            # 1. Find boundary pixels inside the hole adjacent to currently known pixels
            known_u8 = known.astype(np.uint8)
            dilated_known = cv2.dilate(known_u8, kernel_3x3) > 0
            boundary = hole & dilated_known
            by_coords, bx_coords = np.nonzero(boundary)

            # 2. Select boundary pixel with the highest number of known neighbors in its patch
            known_counts = cv2.filter2D(
                known.astype(np.float32), -1, kernel_patch, borderType=cv2.BORDER_CONSTANT
            )
            best_idx = int(np.argmax(known_counts[by_coords, bx_coords]))
            cy, cx = int(by_coords[best_idx]), int(bx_coords[best_idx])

            # 3. Extract target patch and its known-pixel mask
            y1, y2 = cy - half, cy + half + 1
            x1, x2 = cx - half, cx + half + 1
            target_patch = work[y1:y2, x1:x2]
            patch_known = known[y1:y2, x1:x2]
            patch_mask_3c = np.repeat(patch_known[:, :, None].astype(np.float32), 3, axis=2)

            # 4. Find best matching source patch using masked SSD (cv2.TM_SQDIFF)
            ssd_map = cv2.matchTemplate(
                source_region, target_patch, cv2.TM_SQDIFF, mask=patch_mask_3c
            )
            ssd_map[~valid_tl] = np.inf
            best_r, best_c = np.unravel_index(int(np.argmin(ssd_map)), ssd_map.shape)

            # 5. Copy source pixels only into the unknown pixels of the target patch
            best_patch = source_region[best_r : best_r + patch_size, best_c : best_c + patch_size]
            fill_mask = hole[y1:y2, x1:x2].copy()
            work[y1:y2, x1:x2][fill_mask] = best_patch[fill_mask]
            hole[y1:y2, x1:x2][fill_mask] = False
            known[y1:y2, x1:x2][fill_mask] = True

        elapsed = time.perf_counter() - t0
        out_rgb = np.clip(work[half : half + h, half : half + w], 0, 255).astype(np.uint8)
        return InpaintResult(
            method_name=self.name,
            output_rgb=out_rgb,
            runtime_sec=elapsed,
            device="cpu",
        )
