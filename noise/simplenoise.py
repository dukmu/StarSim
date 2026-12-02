"""Simple noise components with fixed parameters (no external dependencies)."""

import numpy as np
from .base import BaseNoise
from ..core.image_with_meta import ImageWithMeta


def _count_limits(img: ImageWithMeta) -> tuple[int, np.dtype]:
    """Get the ADC ceiling and destination dtype."""
    bit_depth = getattr(img.sensor, 'bit_depth', 8)
    dtype = img.image.dtype if np.issubdtype(img.image.dtype, np.integer) else np.dtype(np.float32)
    return 2 ** bit_depth - 1, dtype


class GaussianNoise(BaseNoise):
    """Additive Gaussian noise with fixed mean and sigma.

    Pure numpy implementation - no scikit-image required.
    """

    def __init__(self, mean: float = 0.0, sigma: float = 0.1, p: float = 1.0):
        if not np.isfinite([mean, sigma]).all() or sigma < 0:
            raise ValueError('gaussian noise needs finite mean and non-negative sigma')
        self.mean = mean
        self.sigma = sigma
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        rng = rng or np.random.default_rng()
        image = img.image
        max_value, dtype = _count_limits(img)
        result = np.empty(image.shape, dtype=dtype)
        for start in range(0, len(image), 512):
            chunk = image[start:start + 512]
            noisy = rng.normal(self.mean * max_value, self.sigma * max_value, chunk.shape)
            noisy += chunk
            np.clip(noisy, 0, max_value, out=noisy)
            result[start:start + 512] = noisy
        return img.with_image(result)

    def get_config(self) -> dict:
        return {'type': 'GaussianNoise', 'mean': self.mean, 'sigma': self.sigma}


class SaltPepperNoise(BaseNoise):
    """Salt-and-pepper (impulse) noise with fixed density.

    Pure numpy implementation - no scikit-image required.
    """

    def __init__(self, density: float = 0.01, p: float = 1.0):
        if not 0 <= density <= 1:
            raise ValueError('salt_pepper density must be between 0 and 1')
        self.density = density
        self.p = p

    def invoke(self, img: ImageWithMeta, rng: np.random.Generator = None) -> ImageWithMeta:
        rng = rng or np.random.default_rng()
        max_value, dtype = _count_limits(img)
        h, w = img.image.shape
        noisy = img.image.astype(dtype, copy=True, order='C')
        np.clip(noisy, 0, max_value, out=noisy)
        n_impulses = rng.poisson(h * w * self.density)
        if n_impulses > 0:
            indices = rng.integers(0, h * w, size=n_impulses)
            noisy.reshape(-1)[indices] = max_value

        return img.with_image(noisy)

    def get_config(self) -> dict:
        return {'type': 'SaltPepperNoise', 'density': self.density}


class StrayLightNoise(BaseNoise):
    """Edge glare, a limb gradient or a displaced ring-shaped ghost."""

    def __init__(self, max_intensity=88.0, sigma_ratio=0.3, p=1.0, profile='gaussian',
                 axis_ratio=1.0, angle_deg=None, sources=1, ghost_width_ratio=0.18,
                 stage='post_adc'):
        self.profiles = (profile,) if isinstance(profile, str) else tuple(profile)
        if not self.profiles or set(self.profiles) - {'gaussian', 'limb', 'ghost'}:
            raise ValueError('stray light profile must be gaussian, limb, or ghost')
        values = [max_intensity, sigma_ratio, axis_ratio, ghost_width_ratio]
        if (not np.isfinite(values).all() or max_intensity < 0
                or min(sigma_ratio, axis_ratio, ghost_width_ratio) <= 0):
            raise ValueError('stray light needs finite non-negative intensity and positive widths')
        if not isinstance(sources, int) or sources < 1:
            raise ValueError('stray light sources must be a positive integer')
        if stage not in ('pre_adc', 'post_adc'):
            raise ValueError('stray light stage must be pre_adc or post_adc')
        if angle_deg is not None and not np.isfinite(angle_deg):
            raise ValueError('stray light angle must be finite')
        self.max_intensity = max_intensity
        self.sigma_ratio = sigma_ratio
        self.axis_ratio = axis_ratio
        self.angle_deg = angle_deg
        self.sources = sources
        self.ghost_width_ratio = ghost_width_ratio
        self.stage = stage
        self.p = p

    def _draw_sources(self, h, w, rng):
        for _ in range(self.sources):
            edge = rng.integers(0, 4)
            if edge == 0:
                cx, cy, angle = rng.integers(0, w), 0, -90
            elif edge == 1:
                cx, cy, angle = rng.integers(0, w), h - 1, 90
            elif edge == 2:
                cx, cy, angle = 0, rng.integers(0, h), 180
            else:
                cx, cy, angle = w - 1, rng.integers(0, h), 0
            profile = self.profiles[0] if len(self.profiles) == 1 else rng.choice(self.profiles)
            yield cx, cy, angle if self.angle_deg is None else self.angle_deg, profile

    def invoke(self, img: ImageWithMeta, rng=None) -> ImageWithMeta:
        rng = rng if rng is not None else np.random.default_rng()
        h, w = img.image.shape
        return self._add_fields(img, tuple(self._draw_sources(h, w, rng)), rng)

    def _add_fields(self, img, sources, rng):
        image = img.image
        ceiling, dtype = _count_limits(img)
        h, w = image.shape
        pre_adc = self.stage == 'pre_adc'
        exposure = float(img.extra['exposure_time_s']) if pre_adc else 1.0
        sigma = min(h, w) * self.sigma_ratio
        scale = self.max_intensity * exposure / len(sources)
        result = np.empty(image.shape, dtype=np.float32 if pre_adc else dtype)
        x = np.arange(w, dtype=np.float32)[None, :]
        for start in range(0, h, 512):
            stop = min(start + 512, h)
            y = np.arange(start, stop, dtype=np.float32)[:, None]
            field = np.zeros((stop - start, w), dtype=np.float32)
            for cx, cy, angle, profile in sources:
                c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
                u = ((x - cx) * c + (y - cy) * s) / sigma
                if profile == 'limb':
                    field += np.exp(np.minimum(u, 0))
                    continue
                v = (-(x - cx) * s + (y - cy) * c) / (sigma * self.axis_ratio)
                r2 = u**2 + v**2
                if profile == 'ghost':
                    r2 = ((np.sqrt(r2) - 1) / self.ghost_width_ratio)**2
                field += np.exp(-0.5 * r2)
            field *= scale
            chunk = image[start:stop]
            if pre_adc:
                additive = rng.poisson(field) if img.sensor.shot_noise else field
                result[start:stop] = chunk + additive
            else:
                field += chunk
                np.clip(field, 0, ceiling, out=field)
                result[start:stop] = field
        return img.with_image(result)

    def get_config(self):
        return dict(type=type(self).__name__, max_intensity=self.max_intensity,
                    sigma_ratio=self.sigma_ratio, profile=list(self.profiles),
                    axis_ratio=self.axis_ratio, angle_deg=self.angle_deg,
                    sources=self.sources, ghost_width_ratio=self.ghost_width_ratio,
                    stage=self.stage, p=self.p)


class SmoothStrayLightNoise(StrayLightNoise):
    """Move one glare field continuously with frame timestamp."""

    def __init__(self, max_intensity=45.0, sigma_ratio=0.22,
                 center_start=(0.0, 0.0), velocity=(0.0, 0.0),
                 oscillation=(0.0, 0.0), oscillation_hz=0.0, p=1.0, *,
                 profile='gaussian', axis_ratio=1.0, angle_deg=0.0,
                 ghost_width_ratio=0.18, stage='post_adc'):
        if not isinstance(profile, str):
            raise ValueError('smooth stray light requires a single profile')
        super().__init__(max_intensity, sigma_ratio, p, profile, axis_ratio, 0 if angle_deg is None else angle_deg,
                         ghost_width_ratio=ghost_width_ratio, stage=stage)
        if any(len(pair) != 2 or not np.isfinite(pair).all()
               for pair in (center_start, velocity, oscillation)) or not np.isfinite(oscillation_hz):
            raise ValueError('smooth stray light needs finite two-element position, velocity and oscillation')
        self.center_start = tuple(center_start)
        self.velocity = tuple(velocity)
        self.oscillation = tuple(oscillation)
        self.oscillation_hz = oscillation_hz

    def invoke(self, img: ImageWithMeta, rng=None) -> ImageWithMeta:
        rng = rng if rng is not None else np.random.default_rng()
        h, w = img.image.shape
        t = float(img.extra.get('time_s', 0.0))
        phase = 2 * np.pi * self.oscillation_hz * t
        cx = self.center_start[0] + self.velocity[0] * t
        cy = self.center_start[1] + self.velocity[1] * t
        if self.oscillation_hz:
            cx += self.oscillation[0] * np.sin(phase)
            cy += self.oscillation[1] * np.cos(phase)
        fields = ((cx * max(w - 1, 1), cy * max(h - 1, 1), self.angle_deg, self.profiles[0]),)
        return self._add_fields(img, fields, rng)

    def get_config(self):
        config = super().get_config()
        config.pop('sources')
        return dict(config, profile=self.profiles[0], center_start=list(self.center_start),
                    velocity=list(self.velocity), oscillation=list(self.oscillation),
                    oscillation_hz=self.oscillation_hz)
