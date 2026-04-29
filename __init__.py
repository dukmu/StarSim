"""StarSim - Star image simulation with configurable noise pipeline.

Example usage:
    from StarSim.core import SensorParams, SAOCatalog, BaseStarImage, ImageWithMeta
    from StarSim.noise import GaussianNoise, SaltPepperNoise, MotionBlur
    from StarSim.pipeline import Pipeline

    sensor = SensorParams(image_size=256, fov_deg=8.0)
    catalog = SAOCatalog('StarSim/assets/sao_sample_vmag6.2_th019.csv')
    stars = catalog.load()

    renderer = BaseStarImage()
    img = renderer.generate_from_catalog(stars, sensor, ra_0=0.0, dec_0=0.0)

    # Add motion blur params to extra
    img.extra['wx_deg_s'] = 1.0
    img.extra['wy_deg_s'] = 0.5
    img.extra['exposure_time_s'] = 0.1

    # Build and run pipeline
    pipe = Pipeline()
    pipe.add(GaussianNoise(sigma=0.02))
    pipe.add(MotionBlur(blur_sigma=1.0))
    result = pipe.run(img)

    # result.image is the final image, result.star_coords has the star positions
"""

from .core import (
    SensorParams,
    SAOCatalog,
    RandomCatalog,
    ProjectedStars,
    PSFInterface,
    GaussianPSF,
    BaseStarImage,
    ImageWithMeta,
)
from .noise import (
    BaseNoise,
    GaussianNoise,
    SaltPepperNoise,
    StrayLightNoise,
    MotionBlur,
)
from .pipeline import Pipeline

__all__ = [
    # core
    'SensorParams',
    'SAOCatalog',
    'RandomCatalog',
    'ProjectedStars',
    'PSFInterface',
    'GaussianPSF',
    'BaseStarImage',
    'ImageWithMeta',
    # noise
    'BaseNoise',
    'GaussianNoise',
    'SaltPepperNoise',
    'StrayLightNoise',
    'MotionBlur',
    # pipeline
    'Pipeline',
]
