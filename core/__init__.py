"""StarSim core package."""

from .sensor import SensorParams
from .physics_sensor import PhysicsSensorParams
from .star_catalog import (SAOCatalog, HipparcosCatalog, CSVStarCatalog,
                           RandomCatalog, ProjectedStars, load_catalog)
from .psf import PSFInterface, GaussianPSF
from .physics_psf import PhysicsGaussianPSF
from .star_image import BaseStarImage
from .physics_star_image import PhysicsStarImage
from .attitude import q_to_a, q_dot, rk4_kin
from .image_with_meta import ImageWithMeta
from .renderer_factory import create_sensor, create_physics_sensor, create_renderer

__all__ = [
    # Geometry sensor
    'SensorParams',
    'PhysicsSensorParams',
    # Star catalog
    'SAOCatalog',
    'HipparcosCatalog',
    'CSVStarCatalog',
    'load_catalog',
    'RandomCatalog',
    'ProjectedStars',
    # PSF models
    'PSFInterface',
    'GaussianPSF',
    'PhysicsGaussianPSF',
    # Renderers
    'BaseStarImage',
    'PhysicsStarImage',
    # Attitude kinematics
    'q_to_a',
    'q_dot',
    'rk4_kin',
    # Image container
    'ImageWithMeta',
    # Factory
    'create_sensor',
    'create_physics_sensor',
    'create_renderer',
]
