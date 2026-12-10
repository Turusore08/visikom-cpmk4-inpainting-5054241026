import argparse
from pathlib import Path

from src.application.run_benchmark import RunBenchmarkUseCase
from src.domain.entities import ExperimentConfig
from src.infrastructure.inpainters.factory import InpainterFactory
from src.infrastructure.io.image_repository import LocalImageRepository
from src.infrastructure.masks.square_mask_generator import SquareMaskGenerator
from src.infrastructure.metrics.image_metrics import ImageMetricEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce all CPMK 4 Track I (Inpainting) tables and figures from data/raw/."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-side", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        max_side=args.max_side,
    )

    repository = LocalImageRepository(config.raw_dir)
    mask_generator = SquareMaskGenerator()
    telea = InpainterFactory.create("telea", default_radius=config.default_telea_radius)
    patch_ssd = InpainterFactory.create("patch_ssd", default_patch_size=config.default_patch_size)
    lama = InpainterFactory.create("lama")
    evaluator = ImageMetricEvaluator()

    use_case = RunBenchmarkUseCase(
        repository=repository,
        mask_generator=mask_generator,
        inpainters=[telea, patch_ssd, lama],
        patch_inpainter=patch_ssd,
        evaluator=evaluator,
    )
    outputs = use_case.execute(config)

    print("\n=== Summary Metrics (Mean & Std) ===")
    print(outputs["summary"].to_string())
    print(f"\nAll outputs saved to: {config.output_dir.resolve()}")


if __name__ == "__main__":
    main()
