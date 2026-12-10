from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.domain.entities import ExperimentConfig, InpaintRequest
from src.domain.interfaces import ImageRepository, Inpainter, MaskGenerator, MetricEvaluator
from src.infrastructure.visualization.grid_plotter import (
    make_masked_input,
    save_ablation_plot,
    save_comparison_grid,
)


class RunBenchmarkUseCase:
    """Runs the full reproducible benchmark, ablation study, and qualitative exports."""

    def __init__(
        self,
        repository: ImageRepository,
        mask_generator: MaskGenerator,
        inpainters: List[Inpainter],
        patch_inpainter: Inpainter,
        evaluator: MetricEvaluator,
    ) -> None:
        self._repository = repository
        self._mask_generator = mask_generator
        self._inpainters = inpainters
        self._patch_inpainter = patch_inpainter
        self._evaluator = evaluator

    def execute(self, config: ExperimentConfig) -> Dict[str, pd.DataFrame]:
        config.output_dir.mkdir(parents=True, exist_ok=True)
        grids_dir = config.output_dir / "grids"
        survey_dir = config.output_dir / "survey"
        samples = self._repository.load_all(max_side=config.max_side)

        records = []
        survey_rows = []
        rng_survey = np.random.default_rng(config.seeds[0])

        total = len(samples) * len(config.mask_ratios) * len(config.seeds)
        pbar = tqdm(total=total, desc="Benchmarking")

        for img_idx, sample in enumerate(samples):
            h, w = sample.image_rgb.shape[:2]
            for ratio in config.mask_ratios:
                for seed in config.seeds:
                    mspec = self._mask_generator.generate(h, w, ratio=ratio, seed=seed)
                    req = InpaintRequest(image_rgb=sample.image_rgb, mask=mspec.mask)

                    outputs_for_grid: Dict[str, np.ndarray] = {}
                    for inpainter in self._inpainters:
                        res = inpainter.inpaint(req)
                        score = self._evaluator.evaluate(sample.image_rgb, res.output_rgb, mspec.mask)
                        outputs_for_grid[inpainter.name] = res.output_rgb
                        records.append(
                            {
                                "image": sample.name,
                                "mask_ratio_target": ratio,
                                "mask_ratio_actual": round(mspec.ratio, 4),
                                "seed": seed,
                                "method": inpainter.name,
                                "psnr_full": score.psnr_full,
                                "ssim_full": score.ssim_full,
                                "lpips_full": score.lpips_full,
                                "psnr_mask": score.psnr_mask,
                                "ssim_mask": score.ssim_mask,
                                "lpips_mask": score.lpips_mask,
                                "runtime_sec": res.runtime_sec,
                                "device": res.device,
                            }
                        )

                    # Save visual grids for the first seed of each image & ratio
                    if seed == config.seeds[0]:
                        grid_path = grids_dir / f"{sample.name}_mask{int(ratio * 100)}.png"
                        save_comparison_grid(
                            out_path=grid_path,
                            image_rgb=sample.image_rgb,
                            mask=mspec.mask,
                            bbox=mspec.bbox,
                            outputs=outputs_for_grid,
                            title=f"{sample.name} | Mask {int(ratio * 100)}% (seed={seed})",
                        )

                        # Export blinded samples for >=5 human respondents (first 5 images, 25% mask)
                        if img_idx < 5 and abs(ratio - 0.25) < 1e-6:
                            self._export_survey_case(
                                survey_dir, sample.name, sample.image_rgb, mspec.mask,
                                outputs_for_grid, rng_survey, survey_rows,
                            )

                    pbar.update(1)
        pbar.close()

        df_raw = pd.DataFrame(records)
        df_raw.to_csv(config.output_dir / "metrics_raw.csv", index=False)

        metric_cols = [
            "psnr_full", "ssim_full", "lpips_full",
            "psnr_mask", "ssim_mask", "lpips_mask", "runtime_sec",
        ]
        df_summary = (
            df_raw.groupby(["mask_ratio_target", "method"])[metric_cols]
            .agg(["mean", "std"])
            .round(4)
        )
        df_summary.to_csv(config.output_dir / "metrics_summary.csv")

        if survey_rows:
            survey_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(survey_rows).to_csv(survey_dir / "survey_key.csv", index=False)

        # Run ablation on patch_size (>= 4 values) using 25% mask and first seed
        df_ablation = self._run_ablation(samples, config)
        df_ablation.to_csv(config.output_dir / "ablation_results.csv", index=False)
        save_ablation_plot(df_ablation, config.output_dir / "ablation_plot.png")

        return {"raw": df_raw, "summary": df_summary, "ablation": df_ablation}

    def _run_ablation(self, samples, config: ExperimentConfig) -> pd.DataFrame:
        ablation_records = []
        subset = samples[: min(5, len(samples))]
        seed = config.seeds[0]
        ratio = 0.25

        for sample in tqdm(subset, desc="Ablation (patch_size)"):
            h, w = sample.image_rgb.shape[:2]
            mspec = self._mask_generator.generate(h, w, ratio=ratio, seed=seed)
            for p_size in config.ablation_patch_sizes:
                req = InpaintRequest(
                    image_rgb=sample.image_rgb,
                    mask=mspec.mask,
                    params={"patch_size": p_size},
                )
                res = self._patch_inpainter.inpaint(req)
                score = self._evaluator.evaluate(sample.image_rgb, res.output_rgb, mspec.mask)
                ablation_records.append(
                    {
                        "image": sample.name,
                        "patch_size": p_size,
                        "psnr_mask": score.psnr_mask,
                        "ssim_mask": score.ssim_mask,
                        "lpips_mask": score.lpips_mask,
                        "runtime_sec": res.runtime_sec,
                    }
                )
        return pd.DataFrame(ablation_records)

    @staticmethod
    def _export_survey_case(
        survey_dir: Path,
        image_name: str,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        outputs: Dict[str, np.ndarray],
        rng: np.random.Generator,
        survey_rows: list,
    ) -> None:
        case_dir = survey_dir / image_name
        case_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(make_masked_input(image_rgb, mask)).save(case_dir / "0_input.png")

        methods = list(outputs.keys())
        rng.shuffle(methods)
        labels = ["A", "B", "C"]
        key_entry = {"image": image_name}
        for label, method_name in zip(labels, methods):
            Image.fromarray(outputs[method_name]).save(case_dir / f"option_{label}.png")
            key_entry[f"option_{label}"] = method_name
        survey_rows.append(key_entry)
