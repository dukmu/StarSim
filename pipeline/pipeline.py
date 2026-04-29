"""Chainable noise pipeline with YAML configuration support."""

import yaml
from pathlib import Path
from typing import List, Union

from ..noise.base import BaseNoise
from ..noise.simplenoise import GaussianNoise, SaltPepperNoise, StrayLightNoise
from ..noise.modelednoise import MotionBlur
from ..core.image_with_meta import ImageWithMeta


NOISE_REGISTRY = {
    'gaussian': GaussianNoise,
    'salt_pepper': SaltPepperNoise,
    'stray_light': StrayLightNoise,
    'motion_blur': MotionBlur,
}


class Pipeline:
    """Chainable pipeline for applying noise components to ImageWithMeta.

    Example:
        img = ImageWithMeta(image=base_image, sensor=sensor, ...)
        pipe = Pipeline()
        pipe.add(GaussianNoise(sigma=0.05))
        pipe.add(SaltPepperNoise(density=0.005))
        noisy_img = pipe.run(img)

    For modeled noise (MotionBlur), set params in img.extra before running:
        img.extra['wx_deg_s'] = 1.0
        img.extra['wy_deg_s'] = 0.5
        img.extra['exposure_time_s'] = 0.1
        pipe.add(MotionBlur(blur_sigma=1.0))
        blurred_img = pipe.run(img)
    """

    def __init__(self, components: List[BaseNoise] = None):
        self._components: List[BaseNoise] = components or []

    def add(self, component: BaseNoise) -> 'Pipeline':
        """Add a noise component to the pipeline.

        Returns self for chaining.
        """
        self._components.append(component)
        return self

    def run(self, img: ImageWithMeta) -> ImageWithMeta:
        """Apply all noise components in sequence.

        Args:
            img: ImageWithMeta container with image and star metadata

        Returns:
            ImageWithMeta with all noise applied
        """
        result = img
        for component in self._components:
            if isinstance(component, MotionBlur):
                kwargs = {
                    k: img.extra[k] for k in ['wx_deg_s', 'wy_deg_s', 'exposure_time_s']
                    if k in img.extra
                }
                result = component.invoke(result, **kwargs)
            else:
                result = component.invoke(result)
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
        """
        pipeline = cls()
        chain = config.get('noise_chain', [])
        for item in chain:
            noise_type = item.get('type', '').lower()
            if noise_type not in NOISE_REGISTRY:
                raise ValueError(f"Unknown noise type: {noise_type}")
            noise_cls = NOISE_REGISTRY[noise_type]
            params = {k: v for k, v in item.items() if k != 'type'}
            pipeline.add(noise_cls(**params))
        return pipeline

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> 'Pipeline':
        """Load pipeline from YAML file."""
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        return cls.from_config(config)