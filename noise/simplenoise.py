"""Simple noise components with fixed parameters (no external dependencies)."""

import numpy as np
from .base import BaseNoise
from ..core.image_with_meta import ImageWithMeta


def _as_count_image(img: ImageWithMeta) -> tuple[np.ndarray, float, np.dtype]:
    """Convert to float32 count scale without changing the intended range."""
    image = img.image
    bit_depth = getattr(img.sensor, 'bit_depth', 8)
    max_value = float(2 ** bit_depth - 1)

    if np.issubdtype(image.dtype, np.integer):
        dtype = image.dtype
    else:
        dtype = np.dtype(np.float32)
    return image.astype(np.float32, copy=False), max_value, dtype


def _clip_to_dtype(image: np.ndarray, max_value: float, dtype: np.dtype) -> np.ndarray:
    clipped = np.clip(image, 0, max_value)
    if np.issubdtype(dtype, np.floating):
        return clipped.astype(np.float32, copy=False)
    return clipped.astype(dtype)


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
        image_f, max_value, dtype = _as_count_image(img)

        noise = rng.normal(self.mean * max_value, self.sigma * max_value, image_f.shape)
        noisy = image_f + noise

        return img.with_image(_clip_to_dtype(noisy, max_value, dtype))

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
        image_f, max_value, dtype = _as_count_image(img)

        h, w = image_f.shape
        noisy = image_f.copy()
        n_impulses = rng.poisson(h * w * self.density)
        if n_impulses > 0:
            indices = rng.integers(0, h * w, size=n_impulses)
            noisy.reshape(-1)[indices] = max_value

        return img.with_image(_clip_to_dtype(noisy, max_value, dtype))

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
        image_f, max_value, dtype = _as_count_image(img)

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

        noisy = np.empty_like(image_f, dtype=np.float32)
        x_coords = np.arange(w, dtype=np.float32)[np.newaxis, :]
        sigma2 = np.float32(2.0 * sigma ** 2)
        chunk_rows = 512

        for y0 in range(0, h, chunk_rows):
            y1 = min(h, y0 + chunk_rows)
            y_coords = np.arange(y0, y1, dtype=np.float32)[:, np.newaxis]
            dist2 = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
            stray_light = self.max_intensity * np.exp(-dist2 / sigma2)
            noisy[y0:y1] = image_f[y0:y1] + stray_light.astype(np.float32, copy=False)

        return img.with_image(_clip_to_dtype(noisy, max_value, dtype))

    def get_config(self) -> dict:
        return {
            'type': 'StrayLightNoise',
            'max_intensity': self.max_intensity,
            'sigma_ratio': self.sigma_ratio,
        }

class SmoothStrayLightNoise(BaseNoise):
    """Deterministic moving stray-light glow for video sequences.

    The glow center is computed from frame time stored in ``ImageWithMeta.extra``.
    Coordinates are normalized by image width/height and may be outside [0, 1]
    so the bright source can stay just outside the field of view.
    """

    def __init__(self, max_intensity: float = 45.0, sigma_ratio: float = 0.22,
                 center_start=(0.0, 0.0), velocity=(0.0, 0.0),
                 oscillation=(0.0, 0.0), oscillation_hz: float = 0.0,
                 p: float = 1.0):
        self.max_intensity = max_intensity
        self.sigma_ratio = sigma_ratio
        self.center_start = tuple(center_start)
        self.velocity = tuple(velocity)
        self.oscillation = tuple(oscillation)
        self.oscillation_hz = oscillation_hz
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        image_f, max_value, dtype = _as_count_image(img)
        h, w = image_f.shape[:2]
        t_s = float(getattr(img, 'extra', {}).get('time_s', 0.0))

        phase = np.float32(2.0 * np.pi * self.oscillation_hz * t_s)
        cx_norm = self.center_start[0] + self.velocity[0] * t_s
        cy_norm = self.center_start[1] + self.velocity[1] * t_s
        if self.oscillation_hz != 0.0:
            cx_norm += self.oscillation[0] * float(np.sin(phase))
            cy_norm += self.oscillation[1] * float(np.cos(phase))

        cx = np.float32(cx_norm * max(w - 1, 1))
        cy = np.float32(cy_norm * max(h - 1, 1))
        sigma = min(h, w) * self.sigma_ratio

        noisy = np.empty_like(image_f, dtype=np.float32)
        x_coords = np.arange(w, dtype=np.float32)[np.newaxis, :]
        sigma2 = np.float32(2.0 * sigma ** 2)
        chunk_rows = 512

        for y0 in range(0, h, chunk_rows):
            y1 = min(h, y0 + chunk_rows)
            y_coords = np.arange(y0, y1, dtype=np.float32)[:, np.newaxis]
            dist2 = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
            stray_light = self.max_intensity * np.exp(-dist2 / sigma2)
            noisy[y0:y1] = image_f[y0:y1] + stray_light.astype(np.float32, copy=False)

        return img.with_image(_clip_to_dtype(noisy, max_value, dtype))

    def get_config(self) -> dict:
        return {
            'type': 'SmoothStrayLightNoise',
            'max_intensity': self.max_intensity,
            'sigma_ratio': self.sigma_ratio,
            'center_start': list(self.center_start),
            'velocity': list(self.velocity),
            'oscillation': list(self.oscillation),
            'oscillation_hz': self.oscillation_hz,
        }

