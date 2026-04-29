"""Image container with metadata for pipeline processing."""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .sensor import SensorParams


@dataclass
class ImageWithMeta:
    """Star image bundled with projection metadata.

    This container flows through the noise pipeline, allowing each stage
    to access the original star information (needed for re-rendering with
    motion blur) and camera parameters.

    Attributes:
        image: the image array (uint8 or float32)
        sensor: SensorParams describing the camera/sensor geometry
        ra_0: optical axis RA center (degrees)
        dec_0: optical axis Dec center (degrees)
        roll_deg: rotation about optical axis (degrees, positive = CCW)
        star_coords: (N, 2) array of star pixel coordinates [x, y]
        star_vmag: (N,) array of star visual magnitudes
        star_hr_id: (N,) array of Harvard Revised catalog IDs
        catalog_path: path to the source catalog (if applicable)
        extra: dict for arbitrary additional metadata
    """
    image: np.ndarray
    sensor: SensorParams
    ra_0: float = 0.0
    dec_0: float = 0.0
    roll_deg: float = 0.0
    star_coords: Optional[np.ndarray] = None  # (N, 2) pixel coords
    star_vmag: Optional[np.ndarray] = None     # (N,) vmag
    star_hr_id: Optional[np.ndarray] = None   # (N,) HR IDs
    catalog_path: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def star_count(self) -> int:
        if self.star_coords is None:
            return 0
        return len(self.star_coords)

    def with_image(self, new_image: np.ndarray) -> 'ImageWithMeta':
        """Return a new instance with a different image but same metadata."""
        return ImageWithMeta(
            image=new_image,
            sensor=self.sensor,
            ra_0=self.ra_0,
            dec_0=self.dec_0,
            roll_deg=self.roll_deg,
            star_coords=self.star_coords,
            star_vmag=self.star_vmag,
            star_hr_id=self.star_hr_id,
            catalog_path=self.catalog_path,
            extra=self.extra.copy(),
        )
