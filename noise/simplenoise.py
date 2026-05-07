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

    def invoke(self, img: ImageWithMeta) -> ImageWithMeta:
        image_f = img.image.astype(np.float32)
        if image_f.max() <= 1.0:
            image_f = image_f * 255.0

        noise = np.random.normal(self.mean, self.sigma * 255, image_f.shape)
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

    def invoke(self, img: ImageWithMeta) -> ImageWithMeta:
        noisy = img.image.astype(np.uint8).copy()
        h, w = noisy.shape

        # Each pixel independently becomes salt (255) with probability = density
        mask = np.random.random((h, w)) < self.density
        noisy[mask] = 255

        return img.with_image(noisy)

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

    def invoke(self, img: ImageWithMeta) -> ImageWithMeta:
        h, w = img.image.shape[:2]

        edge_options = [
            (0, np.random.randint(0, w)),
            (h - 1, np.random.randint(0, w)),
            (np.random.randint(0, h), 0),
            (np.random.randint(0, h), w - 1),
        ]
        cy, cx = edge_options[np.random.randint(0, 4)]
        sigma = min(h, w) * self.sigma_ratio

        y_coords, x_coords = np.mgrid[0:h, 0:w]
        stray_light = self.max_intensity * np.exp(
            -((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2)
        )

        noisy = np.clip(img.image.astype(np.float32) + stray_light, 0, 255).astype(np.uint8)
        return img.with_image(noisy)

    def get_config(self) -> dict:
        return {
            'type': 'StrayLightNoise',
            'max_intensity': self.max_intensity,
            'sigma_ratio': self.sigma_ratio,
        }
