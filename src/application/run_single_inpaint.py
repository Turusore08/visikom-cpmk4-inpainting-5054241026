from typing import Dict, Iterable, Optional
import numpy as np

from src.domain.entities import InpaintRequest, InpaintResult, MetricScore
from src.domain.interfaces import Inpainter, MetricEvaluator


class RunSingleInpaintUseCase:
    """Executes one or more inpainters on a single image + mask pair."""

    def __init__(
        self,
        inpainters: Iterable[Inpainter],
        evaluator: Optional[MetricEvaluator] = None,
    ) -> None:
        self._inpainters = list(inpainters)
        self._evaluator = evaluator

    def execute(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        params_by_method: Optional[Dict[str, dict]] = None,
        compute_metrics: bool = False,
    ) -> tuple[Dict[str, InpaintResult], Dict[str, MetricScore]]:
        params_by_method = params_by_method or {}
        results: Dict[str, InpaintResult] = {}
        scores: Dict[str, MetricScore] = {}

        for inpainter in self._inpainters:
            req = InpaintRequest(
                image_rgb=image_rgb,
                mask=mask,
                params=params_by_method.get(inpainter.name, {}),
            )
            res = inpainter.inpaint(req)
            results[inpainter.name] = res
            if compute_metrics and self._evaluator is not None:
                scores[inpainter.name] = self._evaluator.evaluate(
                    ground_truth_rgb=image_rgb,
                    predicted_rgb=res.output_rgb,
                    mask=mask,
                )
        return results, scores
