"""StarSim - Star image simulation with configurable noise pipeline.

Example usage:
    from StarSim.core import SensorParams, HipparcosCatalog, BaseStarImage
    from StarSim.noise import GaussianNoise, SaltPepperNoise
    from StarSim.pipeline import Pipeline

    sensor = SensorParams(image_size=256, fov_deg=8.0)
    catalog = HipparcosCatalog('StarSim/assets/hipparcos_v6p2.csv')
    stars = catalog.load()

    # Motion blur is integrated into the renderer
    renderer = BaseStarImage()
    img = renderer.generate_from_catalog(
        stars, sensor, ra_0=0.0, dec_0=0.0,
        wx_rad_s=0.0175, wy_rad_s=0.0087, wz_rad_s=0.0, exposure_time_s=0.1
    )

    # Build and run noise pipeline (motion blur is NOT in pipeline)
    pipe = Pipeline()
    pipe.add(GaussianNoise(sigma=0.02))
    result = pipe.run(img)

    # result.image is the final image, result.star_coords has the star positions
"""

from .core import (
    SensorParams,
    PhysicsSensorParams,
    SAOCatalog,
    HipparcosCatalog,
    CSVStarCatalog,
    load_catalog,
    RandomCatalog,
    ProjectedStars,
    PSFInterface,
    GaussianPSF,
    PhysicsGaussianPSF,
    BaseStarImage,
    PhysicsStarImage,
    ImageWithMeta,
    q_to_a,
    q_dot,
    rk4_kin,
    create_sensor,
    create_physics_sensor,
    create_renderer,
)
from .noise import (
    BaseNoise,
    GaussianNoise,
    SaltPepperNoise,
    StrayLightNoise,
)
from .pipeline import Pipeline

__all__ = [
    # core - sensor
    'SensorParams',
    'PhysicsSensorParams',
    # core - catalog
    'SAOCatalog',
    'HipparcosCatalog',
    'CSVStarCatalog',
    'load_catalog',
    'RandomCatalog',
    'ProjectedStars',
    # core - PSF
    'PSFInterface',
    'GaussianPSF',
    'PhysicsGaussianPSF',
    # core - renderer
    'BaseStarImage',
    'PhysicsStarImage',
    # core - attitude
    'q_to_a',
    'q_dot',
    'rk4_kin',
    # core - image
    'ImageWithMeta',
    # core - factory
    'create_sensor',
    'create_physics_sensor',
    'create_renderer',
    # noise
    'BaseNoise',
    'GaussianNoise',
    'SaltPepperNoise',
    'StrayLightNoise',
    # pipeline
    'Pipeline',
]
