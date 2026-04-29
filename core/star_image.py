"""Base star image generation."""

import numpy as np
from .sensor import SensorParams
from .psf import PSFInterface, GaussianPSF
from .star_catalog import ProjectedStars
from .image_with_meta import ImageWithMeta


def vmag_to_gray(vmag: np.ndarray) -> np.ndarray:
    """Convert visual magnitude to gray value.

    Formula: gray = 255 / (2.51^(vmag - 5))
    Brighter stars (lower vmag) produce higher gray values.
    """
    gray = 255.0 / (2.51 ** (vmag - 5.0))
    return np.clip(gray, 0, 255)


class BaseStarImage:
    """Generates base star images from projected stars using a PSF model.

    This class handles the rendering of stars onto a 2D image plane using
    a configurable point spread function. It does not apply noise — that
    is handled by the noise pipeline separately.
    """

    def __init__(self, psf: PSFInterface = None):
        self.psf = psf or GaussianPSF(sigma=0.45)

    def generate(self, projected_stars: ProjectedStars,
                 sensor: SensorParams,
                 ra_0: float = 0.0, dec_0: float = 0.0,
                 roll_deg: float = 0.0,
                 catalog_path: str = None) -> ImageWithMeta:
        """Render star image.

        Args:
            projected_stars: ProjectedStars instance with pixel coords and vmag
            sensor: SensorParams describing the sensor geometry
            ra_0, dec_0: optical axis center in degrees
            roll_deg: rotation about optical axis in degrees
            catalog_path: optional path to source catalog

        Returns:
            ImageWithMeta containing the float32 image and star metadata
            (values can exceed 255 before clipping)
        """
        image = np.zeros((sensor.image_size, sensor.image_size), dtype=np.float32)

        px = projected_stars.pixel_coords[:, 0]
        py = projected_stars.pixel_coords[:, 1]
        vmag = projected_stars.vmag

        # Convert vmag to amplitude (gray value at peak)
        amplitudes = vmag_to_gray(vmag)

        for i in range(len(px)):
            cx = px[i]
            cy = py[i]
            amp = amplitudes[i]

            x_center_pixel = int(np.floor(cx))
            y_center_pixel = int(np.floor(cy))
            x_center = x_center_pixel + 0.5
            y_center = y_center_pixel + 0.5

            psf_patch, (x_min, x_max, y_min, y_max) = self.psf.generate(
                x_center, y_center, amp, sensor.image_size
            )

            if psf_patch.size > 0 and psf_patch.max() > 0:
                image[y_min:y_max, x_min:x_max] += psf_patch

        return ImageWithMeta(
            image=image,
            sensor=sensor,
            ra_0=ra_0,
            dec_0=dec_0,
            roll_deg=roll_deg,
            star_coords=projected_stars.pixel_coords,
            star_vmag=vmag,
            star_hr_id=projected_stars.hr_id,
            catalog_path=catalog_path,
        )

    def generate_from_catalog(self, catalog_stars: np.ndarray,
                               sensor: SensorParams,
                               ra_0: float = 0.0, dec_0: float = 0.0,
                               roll_deg: float = 0.0,
                               catalog_path: str = None) -> ImageWithMeta:
        """Convenience method: project catalog stars then render.

        Args:
            catalog_stars: (N, 4) array [ra_deg, dec_deg, vmag, hr_id]
            sensor: SensorParams instance
            ra_0, dec_0: optical axis center in degrees
            roll_deg: rotation about optical axis in degrees
            catalog_path: optional path to source catalog

        Returns:
            ImageWithMeta containing the rendered image and metadata
        """
        projected = ProjectedStars.from_catalog(catalog_stars, sensor, ra_0, dec_0, roll_deg)
        return self.generate(projected, sensor, ra_0, dec_0, roll_deg, catalog_path)
