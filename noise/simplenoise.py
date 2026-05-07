"""Simple noise components with fixed parameters (no external dependencies)."""

import numpy as np
from .base import BaseNoise
from ..core.image_with_meta import ImageWithMeta


class GaussianNoise(BaseNoise):
    """Additive Gaussian noise with fixed mean and sigma.

    Pure numpy implementation - no scikit-image required.
    """

    def __init__(self, mean: float = 0.0, sigma: float = 0.1, p: float = 1.0):
        self.mean = mean
        self.sigma = sigma
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        rng = rng or np.random.default_rng()
        image_f = img.image.astype(np.float32)

        # Simple model: normalized [0,1] -> scale to 255
        if image_f.max() <= 1.0:
            image_f = image_f * 255.0

        noise = rng.normal(self.mean * 255.0, self.sigma * 255.0, image_f.shape)
        noisy = image_f + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        return img.with_image(noisy)

    def get_config(self) -> dict:
        return {'type': 'GaussianNoise', 'mean': self.mean, 'sigma': self.sigma}


class SaltPepperNoise(BaseNoise):
    """Salt-and-pepper (impulse) noise with fixed density.

    Pure numpy implementation - no scikit-image required.
    """

    def __init__(self, density: float = 0.01, p: float = 1.0):
        self.density = density
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        rng = rng or np.random.default_rng()
        image_f = img.image.astype(np.float32)

        if image_f.max() <= 1.0:
            image_f = image_f * 255.0

        h, w = image_f.shape
        mask = rng.random((h, w)) < self.density
        noisy = image_f.copy()
        noisy[mask] = 255.0

        return img.with_image(noisy.astype(np.uint8))

    def get_config(self) -> dict:
        return {'type': 'SaltPepperNoise', 'density': self.density}


class StrayLightNoise(BaseNoise):
    """Non-uniform background illumination simulating stray light.

    Models a Gaussian glow near one of the image edges, representing
    light scatter from a bright source just outside the field of view.
    """

    def __init__(self, max_intensity: float = 88.0, sigma_ratio: float = 0.3, p: float = 1.0):
        self.max_intensity = max_intensity
        self.sigma_ratio = sigma_ratio
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        rng = rng or np.random.default_rng()
        image_f = img.image.astype(np.float32)

        if image_f.max() <= 1.0:
            image_f = image_f * 255.0

        h, w = image_f.shape[:2]

        # Select edge (0=top, 1=bottom, 2=left, 3=right)
        edge_idx = rng.integers(0, 4)
        if edge_idx == 0:
            cy, cx = 0, rng.integers(0, w)
        elif edge_idx == 1:
            cy, cx = h - 1, rng.integers(0, w)
        elif edge_idx == 2:
            cy, cx = rng.integers(0, h), 0
        else:
            cy, cx = rng.integers(0, h), w - 1

        sigma = min(h, w) * self.sigma_ratio

        y_coords, x_coords = np.mgrid[0:h, 0:w]
        stray_light = self.max_intensity * np.exp(
            -((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2)
        )

        noisy = image_f + stray_light
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)

        return img.with_image(noisy)

    def get_config(self) -> dict:
        return {
            'type': 'StrayLightNoise',
            'max_intensity': self.max_intensity,
            'sigma_ratio': self.sigma_ratio,
        }
