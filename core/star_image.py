"""Fast grayscale star rendering with the shared camera motion geometry."""

import numpy as np

from .sensor import SensorParams
from .psf import PSFInterface, GaussianPSF
from .star_catalog import ProjectedStars
from .image_with_meta import ImageWithMeta
from .motion import exposure_catalog, integrate_exposure, motion_active


def vmag_to_gray(vmag: np.ndarray) -> np.ndarray:
    """Convert visual magnitude to gray value.

    Formula: gray = 255 / (2.51^(vmag - 5))
    Brighter stars (lower vmag) produce higher gray values.
    """
    gray = 255.0 / (2.51 ** (vmag - 5.0))
    return np.clip(gray, 0, 255)


class BaseStarImage:
    """Render Gaussian PSFs with an empirical magnitude-to-count mapping."""

    def __init__(self, psf: PSFInterface = None):
        self.psf = psf or GaussianPSF(sigma=0.45)

    def generate(self, projected_stars: ProjectedStars,
                 sensor: SensorParams,
                 ra_0: float = 0.0, dec_0: float = 0.0,
                 roll_deg: float = 0.0,
                 catalog_path: str = None,
                 # Motion blur params (rad/s) - same signature as PhysicsStarImage
                 wx_rad_s: float = 0.0, wy_rad_s: float = 0.0, wz_rad_s: float = 0.0,
                 exposure_time_s: float = 0.0) -> ImageWithMeta:
        """Render star image with optional simple motion blur.

        Args:
            projected_stars: ProjectedStars instance with pixel coords and vmag
            sensor: SensorParams describing the sensor geometry
            ra_0, dec_0: optical axis center in degrees
            roll_deg: rotation about optical axis in degrees
            catalog_path: optional path to source catalog
            wx_rad_s: angular velocity about the camera's column axis, rad/s
            wy_rad_s: angular velocity about the camera's row axis, rad/s
            wz_rad_s: angular velocity about optical axis, rad/s
            exposure_time_s: exposure duration in seconds

        Returns:
            ImageWithMeta containing the float32 image and star metadata
        """
        pose = (ra_0, dec_0, roll_deg)
        omega = (wx_rad_s, wy_rad_s, wz_rad_s)
        visible = slice(None)
        coords = projected_stars.pixel_coords
        extra = {}
        if motion_active(omega, exposure_time_s):
            image, visible, coords, extra = integrate_exposure(
                projected_stars, sensor, self.psf, pose, omega, exposure_time_s,
                vmag_to_gray(projected_stars.vmag))
        else:
            image = self._render_static(projected_stars, sensor)

        return ImageWithMeta(
            image=image, sensor=sensor, ra_0=ra_0, dec_0=dec_0, roll_deg=roll_deg,
            star_coords=coords, star_vmag=projected_stars.vmag[visible],
            star_hr_id=projected_stars.hr_id[visible], catalog_path=catalog_path, extra=extra,
        )

    def _render_static(self, projected_stars: ProjectedStars, sensor: SensorParams) -> np.ndarray:
        """Render static star image without motion blur."""
        image = np.zeros((sensor.image_size, sensor.image_size), dtype=np.float32)
        self._add_stars_to_image(image, projected_stars, sensor)
        return image

    def _add_stars_to_image(self, image: np.ndarray, projected_stars: ProjectedStars,
                            sensor: SensorParams) -> None:
        """Add star PSF contributions to image array (in-place)."""
        px = projected_stars.pixel_coords[:, 0]
        py = projected_stars.pixel_coords[:, 1]
        vmag = projected_stars.vmag
        amplitudes = vmag_to_gray(vmag)

        for i in range(len(px)):
            cx = px[i]
            cy = py[i]
            amp = amplitudes[i]

            psf_patch, (x_min, x_max, y_min, y_max) = self.psf.generate(
                cx + 0.5, cy + 0.5, amp, sensor.image_size
            )

            if psf_patch.size > 0 and psf_patch.max() > 0:
                image[y_min:y_max, x_min:x_max] += psf_patch

    def generate_from_catalog(self, catalog_stars: np.ndarray,
                               sensor: SensorParams,
                               ra_0: float = 0.0, dec_0: float = 0.0,
                               roll_deg: float = 0.0,
                               catalog_path: str = None,
                               wx_rad_s: float = 0.0, wy_rad_s: float = 0.0,
                               wz_rad_s: float = 0.0,
                               exposure_time_s: float = 0.0) -> ImageWithMeta:
        """Convenience method: project catalog stars then render.

        Args:
            catalog_stars: (N, 4) array [ra_deg, dec_deg, vmag, hr_id]
            sensor: SensorParams instance
            ra_0, dec_0: optical axis center in degrees
            roll_deg: rotation about optical axis in degrees
            catalog_path: optional path to source catalog
            wx_rad_s: angular velocity about X, rad/s
            wy_rad_s: angular velocity about Y, rad/s
            wz_rad_s: angular velocity about optical axis, rad/s
            exposure_time_s: exposure time in seconds

        Returns:
            ImageWithMeta containing the rendered image and metadata
        """
        projected = exposure_catalog(catalog_stars, sensor, (ra_0, dec_0, roll_deg),
                                     (wx_rad_s, wy_rad_s, wz_rad_s), exposure_time_s, self.psf)
        return self.generate(projected, sensor, ra_0, dec_0, roll_deg,
                            catalog_path, wx_rad_s, wy_rad_s, wz_rad_s, exposure_time_s)
