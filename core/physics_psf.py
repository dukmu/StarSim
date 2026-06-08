"""Physics-based Gaussian PSF with analytical pixel integration.

Uses the error function (erf) for analytical integration of the Gaussian
over pixel bounds, giving ~100x speedup over element-wise quad() calls.

Reference: Tjorven et al., "An Accurate and Efficient Gaussian Fit Centroiding
Algorithm for Star Trackers," J. Astronautical Sciences, 2014.
"""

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
        self.sigma = sigma

    def generate(self, center_x: float, center_y: float, amplitude: float,
                 image_size: int) -> tuple:
        """Generate physics-based Gaussian PSF patch.

        @param center_x, center_y: PSF center coordinates (pixel units, sub-pixel)
        @param amplitude: peak electron count (at centroid pixel)
        @param image_size: full image size (used for boundary checks)
        @return: (psf_patch, (x_min, x_max, y_min, y_max))
        """
        radius = int(np.ceil(3 * self.sigma))
        x_min = max(0, int(center_x) - radius)
        x_max = min(image_size, int(center_x) + radius + 1)
        y_min = max(0, int(center_y) - radius)
        y_max = min(image_size, int(center_y) + radius + 1)

        if x_min >= x_max or y_min >= y_max:
            return np.zeros((0, 0), dtype=np.float32), (0, 0, 0, 0)

        # Vectorized 1D Gaussian integral for each pixel coordinate
        # Integral of normalized Gaussian over [x_i-0.5, x_i+0.5]:
        # g_x[i] = 0.5 * [erf((x_i+0.5-μ)/(σ√2)) - erf((x_i-0.5-μ)/(σ√2))]
        sigma = self.sigma
        sqrt2 = np.sqrt(2.0)
        half = 0.5

        x_coords = np.arange(x_min, x_max, dtype=np.float32) + 0.5  # pixel centers
        y_coords = np.arange(y_min, y_max, dtype=np.float32) + 0.5

        # 1D integrals using erf
        a_x = (x_coords - 0.5 - center_x) / (sigma * sqrt2)
        b_x = (x_coords + 0.5 - center_x) / (sigma * sqrt2)
        g_x = half * (erf(b_x) - erf(a_x))

        a_y = (y_coords - 0.5 - center_y) / (sigma * sqrt2)
        b_y = (y_coords + 0.5 - center_y) / (sigma * sqrt2)
        g_y = half * (erf(b_y) - erf(a_y))

        # Outer product: g_xy[i,j] = g_x[i] * g_y[j]
        patch = amplitude * np.outer(g_y, g_x)

        return patch.astype(np.float32, copy=False), (x_min, x_max, y_min, y_max)

    def to_dict(self) -> dict:
        return {'type': 'PhysicsGaussianPSF', 'sigma': self.sigma}
