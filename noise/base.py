"""Base noise component interface."""

from abc import ABC, abstractmethod
import numpy as np

from ..core.image_with_meta import ImageWithMeta


class BaseNoise(ABC):
    """Abstract base class for noise generators.

    All noise components implement an `invoke` method that takes an
    ImageWithMeta and returns an ImageWithMeta with the noise applied.
    """

    @abstractmethod
    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        """Apply noise to image.

        Args:
            img: ImageWithMeta container with image and star metadata
            rng: random number generator (optional, for reproducibility)

        Returns:
            ImageWithMeta with noise applied
        """
        pass

    def get_config(self) -> dict:
        """Return current configuration as a dict."""
        return {'type': self.__class__.__name__}
