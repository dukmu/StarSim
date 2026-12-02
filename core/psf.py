"""PSF models for star rendering."""

from abc import ABC, abstractmethod
import math
import numpy as np


class PSFInterface(ABC):
    """Abstract base class for PSF models."""

    @abstractmethod
    def generate(self, center_x: float, center_y: float, amplitude: float,
                 image_size: int) -> tuple:
        """Generate PSF patch.

        Args:
            center_x, center_y: PSF center coordinates (pixel units, sub-pixel)
            amplitude: peak intensity (gray value)
            image_size: full image size (used for boundary checks)

        Returns:
            (psf_patch, (x_min, x_max, y_min, y_max)) where patch is the
            PSF contribution array and the tuple describes the region.
        """
        pass

    def to_dict(self) -> dict:
        """Return configuration as dict."""
        return {'type': self.__class__.__name__}


class GaussianPSF(PSFInterface):
    """2D Gaussian PSF.

    g(x,y) = A * exp(-r²/(2σ²))
    where r² = (x-x₀)² + (y-y₀)²
    """

    def __init__(self, sigma: float = 0.45):
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('PSF sigma must be finite and positive')
        self.sigma = sigma
        self.radius = math.ceil(3 * sigma)

    def generate(self, center_x: float, center_y: float, amplitude: float,
                 image_size: int) -> tuple:
        x, y = math.floor(center_x), math.floor(center_y)
        x_min, x_max = max(0, x - self.radius), min(image_size, x + self.radius + 1)
        y_min, y_max = max(0, y - self.radius), min(image_size, y + self.radius + 1)

        if x_min >= x_max or y_min >= y_max:
            return np.zeros((0, 0), dtype=np.float32), (0, 0, 0, 0)

        y_coords = (np.arange(y_min, y_max, dtype=np.float32) + 0.5)[:, np.newaxis]
        x_coords = (np.arange(x_min, x_max, dtype=np.float32) + 0.5)[np.newaxis, :]

        r_squared = (x_coords - center_x)**2 + (y_coords - center_y)**2
        gaussian = amplitude * np.exp(-r_squared / (2 * self.sigma**2))

        return gaussian.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)

    def to_dict(self) -> dict:
        return {'type': 'GaussianPSF', 'sigma': self.sigma}
