from abc import ABC, abstractmethod
from typing import List
import numpy as np

from src.domain.entities import (
    ImageSample,
    InpaintRequest,
    InpaintResult,
    MaskSpec,
    MetricScore,
)


class Inpainter(ABC):
    """Strategy interface for image inpainting algorithms."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the inpainting method."""

    @abstractmethod
    def inpaint(self, request: InpaintRequest) -> InpaintResult:
        """Fill missing regions specified by request.mask in request.image_rgb."""


class MaskGenerator(ABC):
    """Strategy interface for generating binary inpainting masks."""

    @abstractmethod
    def generate(self, height: int, width: int, ratio: float, seed: int) -> MaskSpec:
        """Generate a binary mask covering approximately `ratio` of image area."""


class MetricEvaluator(ABC):
    """Interface for computing quantitative image quality metrics."""

    @abstractmethod
    def evaluate(
        self,
        ground_truth_rgb: np.ndarray,
        predicted_rgb: np.ndarray,
        mask: np.ndarray,
    ) -> MetricScore:
        """Compute full-image and mask-region quality metrics."""


class ImageRepository(ABC):
    """Repository interface for loading dataset images."""

    @abstractmethod
    def load_all(self, max_side: int = 512) -> List[ImageSample]:
        """Load all raw images, resized cleanly while keeping aspect ratio."""
