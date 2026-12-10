from typing import Dict, Type

from src.domain.interfaces import Inpainter
from src.infrastructure.inpainters.lama_inpainter import LamaInpainter
from src.infrastructure.inpainters.patch_ssd_inpainter import PatchSsdInpainter
from src.infrastructure.inpainters.telea_inpainter import TeleaInpainter


class InpainterFactory:
    """Factory for instantiating inpainting strategies by name."""

    _REGISTRY: Dict[str, Type[Inpainter]] = {
        "telea": TeleaInpainter,
        "patch_ssd": PatchSsdInpainter,
        "lama": LamaInpainter,
    }

    @classmethod
    def available_methods(cls) -> tuple[str, ...]:
        return tuple(cls._REGISTRY.keys())

    @classmethod
    def create(cls, method_name: str, **kwargs) -> Inpainter:
        key = method_name.strip().lower()
        if key not in cls._REGISTRY:
            raise ValueError(
                f"Unknown inpainting method '{method_name}'. "
                f"Available: {', '.join(cls._REGISTRY.keys())}"
            )
        return cls._REGISTRY[key](**kwargs)
