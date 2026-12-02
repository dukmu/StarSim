"""Physics-based Gaussian PSF with analytical pixel integration.

Uses the error function (erf) for analytical integration of the Gaussian
over pixel bounds, giving ~100x speedup over element-wise quad() calls.

Reference: Tjorven et al., "An Accurate and Efficient Gaussian Fit Centroiding
Algorithm for Star Trackers," J. Astronautical Sciences, 2014.
"""

import math

import numpy as np
from scipy.special import erf

from .psf import PSFInterface


class PhysicsGaussianPSF(PSFInterface):
    """2D Gaussian PSF with analytical pixel integration.

    Analytically integrates the 1D Gaussian PSF over each pixel's
    rectangular bounds using erf, giving physically accurate photon
    counts per pixel with ~100x speedup over quad-based integration.

    The 2D Gaussian is separable:
        g(x,y) = g_x(x) * g_y(y)
    where each 1D component is integrated over the pixel cell.
    """

    def __init__(self, sigma: float = 0.85):
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError('PSF sigma must be finite and positive')
        self.sigma = sigma
        self.radius = math.ceil(3 * sigma)
        self._inverse_width = 1 / (sigma * math.sqrt(2))

    def generate(self, center_x: float, center_y: float, amplitude: float,
                 image_size: int) -> tuple:
        """Generate physics-based Gaussian PSF patch.

        @param center_x, center_y: PSF center coordinates (pixel units, sub-pixel)
        @param amplitude: total electrons in the unbounded Gaussian
        @param image_size: full image size (used for boundary checks)
        @return: (psf_patch, (x_min, x_max, y_min, y_max))
        """
        x, y = math.floor(center_x), math.floor(center_y)
        x_min, x_max = max(0, x - self.radius), min(image_size, x + self.radius + 1)
        y_min, y_max = max(0, y - self.radius), min(image_size, y + self.radius + 1)

        if x_min >= x_max or y_min >= y_max:
            return np.zeros((0, 0), dtype=np.float32), (0, 0, 0, 0)

        x_edges = (np.arange(x_min, x_max + 1) - center_x) * self._inverse_width
        y_edges = (np.arange(y_min, y_max + 1) - center_y) * self._inverse_width
        patch = (0.25 * amplitude) * np.outer(np.diff(erf(y_edges)), np.diff(erf(x_edges)))

        return patch.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)

    def to_dict(self) -> dict:
        return {'type': 'PhysicsGaussianPSF', 'sigma': self.sigma}
