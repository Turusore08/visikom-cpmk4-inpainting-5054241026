import argparse
from pathlib import Path
from PIL import Image

from src.application.run_single_inpaint import RunSingleInpaintUseCase
from src.infrastructure.inpainters.factory import InpainterFactory
from src.infrastructure.io.image_repository import load_binary_mask, load_rgb_image
from src.infrastructure.metrics.image_metrics import ImageMetricEvaluator
from src.infrastructure.visualization.grid_plotter import save_comparison_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLI Live Demo for unseen image and mask inpainting."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--mask", type=Path, required=True, help="Path to binary mask (white=hole).")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["telea", "patch_ssd", "lama"],
        choices=list(InpainterFactory.available_methods()),
        help="Inpainting methods to run.",
    )
    parser.add_argument("--patch-size", type=int, default=9, help="Patch size for patch_ssd.")
    parser.add_argument("--telea-radius", type=int, default=3, help="Radius for Telea inpainting.")
    parser.add_argument("--max-side", type=int, default=512, help="Max image side (0 = no resize).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    parser.add_argument("--eval-metrics", action="store_true", help="Compute PSNR/SSIM/LPIPS vs input.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_side = None if args.max_side <= 0 else args.max_side
    image_rgb = load_rgb_image(args.image, max_side=max_side)
    mask = load_binary_mask(args.mask, target_shape=image_rgb.shape[:2])

    inpainters = [InpainterFactory.create(m) for m in args.methods]
    evaluator = ImageMetricEvaluator() if args.eval_metrics else None
    use_case = RunSingleInpaintUseCase(inpainters=inpainters, evaluator=evaluator)

    params = {
        "telea": {"radius": args.telea_radius},
        "patch_ssd": {"patch_size": args.patch_size},
    }
    results, scores = use_case.execute(
        image_rgb=image_rgb,
        mask=mask,
        params_by_method=params,
        compute_metrics=args.eval_metrics,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs_rgb = {}
    for name, res in results.items():
        outputs_rgb[name] = res.output_rgb
        out_file = args.output_dir / f"{args.image.stem}_{name}.png"
        Image.fromarray(res.output_rgb).save(out_file)
        msg = f"[{name}] runtime={res.runtime_sec:.4f}s device={res.device} -> {out_file}"
        if name in scores:
            sc = scores[name]
            msg += f" | PSNR_mask={sc.psnr_mask:.2f} SSIM_mask={sc.ssim_mask:.4f} LPIPS_mask={sc.lpips_mask:.4f}"
        print(msg)

    # Compute mask bbox for boundary zoom grid
    ys, xs = (mask > 0).nonzero()
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else (0, 0, 16, 16)
    grid_path = args.output_dir / f"{args.image.stem}_comparison.png"
    save_comparison_grid(grid_path, image_rgb, mask, bbox, outputs_rgb, title=f"Demo: {args.image.name}")
    print(f"Comparison grid saved to: {grid_path}")


if __name__ == "__main__":
    main()
