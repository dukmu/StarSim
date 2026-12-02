"""Chainable noise pipeline with YAML configuration support."""

import yaml
import numpy as np
from pathlib import Path
from typing import List, Union

from ..noise.base import BaseNoise
from ..noise.simplenoise import GaussianNoise, SaltPepperNoise, StrayLightNoise, SmoothStrayLightNoise
from ..core.image_with_meta import ImageWithMeta


NOISE_REGISTRY = {
    'gaussian': GaussianNoise,
    'salt_pepper': SaltPepperNoise,
    'stray_light': StrayLightNoise,
    'smooth_stray_light': SmoothStrayLightNoise,
}


class Pipeline:
    """Chainable pipeline for applying noise components to ImageWithMeta.

    Motion blur is integrated into the star rendering (BaseStarImage for simple,
    PhysicsStarImage for physics), so it is NOT part of the noise pipeline.

    Example:
        img = ImageWithMeta(image=base_image, sensor=sensor, ...)
        pipe = Pipeline()
        pipe.add(GaussianNoise(sigma=0.05))
        pipe.add(SaltPepperNoise(density=0.005))
        noisy_img = pipe.run(img)
    """

    def __init__(self, components: List[BaseNoise] = None):
        self._components: List[BaseNoise] = components or []

    def add(self, component: BaseNoise) -> 'Pipeline':
        """Add a noise component to the pipeline.

        Returns self for chaining.
        """
        self._components.append(component)
        return self

    def run(self, img: ImageWithMeta, rng=None, stage='post_adc') -> ImageWithMeta:
        """Apply all noise components in sequence.

        Args:
            img: ImageWithMeta container with image and star metadata
            rng: random number generator (optional)

        Returns:
            ImageWithMeta with all noise applied
        """
        rng = rng or np.random.default_rng()
        result = img
        for component in self._components:
            if getattr(component, 'stage', 'post_adc') != stage:
                continue
            p = getattr(component, 'p', 1.0)
            if p >= 1.0 or rng.random() < p:
                result = component.invoke(result, rng=rng)
        return result

    def get_config(self) -> dict:
        return {
            'components': [c.get_config() for c in self._components]
        }

    @classmethod
    def from_config(cls, config: dict) -> 'Pipeline':
        """Build pipeline from config dict.

        Config format:
            noise_chain:
              - type: gaussian
                mean: 0.0
                sigma: 0.05
                p: 1.0
              - type: salt_pepper
                density: 0.000001
                p: 0.5
        """
        pipeline = cls()
        chain = config.get('noise_chain', [])
        for item in chain:
            noise_type = item.get('type', '').lower()
            p = item.get('p', 1.0)
            if not 0 <= p <= 1:
                raise ValueError(f'{noise_type}.p must be between 0 and 1')
            if noise_type == 'motion_blur':
                continue
            if noise_type not in NOISE_REGISTRY:
                raise ValueError(f'Unknown noise component: {noise_type!r}')
            params = {k: v for k, v in item.items() if k not in ('type', 'p')}
            component = NOISE_REGISTRY[noise_type](**params, p=p)
            if getattr(component, 'stage', None) == 'pre_adc' and config.get('imaging_model') != 'physics':
                raise ValueError('pre_adc stray light requires imaging_model: physics')
            pipeline.add(component)
        return pipeline

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'Pipeline':
        """Load pipeline from YAML file."""
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return cls.from_config(config)
