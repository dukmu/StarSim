"""StarSim core package."""

from .sensor import SensorParams
from .star_catalog import SAOCatalog, RandomCatalog, ProjectedStars
from .psf import PSFInterface, GaussianPSF
from .star_image import BaseStarImage
from .image_with_meta import ImageWithMeta

__all__ = [
    'SensorParams',
    'SAOCatalog',
    'RandomCatalog',
    'ProjectedStars',
    'PSFInterface',
    'GaussianPSF',
    'BaseStarImage',
    'ImageWithMeta',
]