"""Base star image generation with integrated simple motion blur.

Simple motion blur uses shift-and-add in the image plane:
- Render the static star image once
- Apply angular velocity as image-plane shifts
- Accumulate N sub-frames along the motion trajectory
- Average to simulate motion smear

This is a fast engineering approximation. For physics-based motion
smear (quaternion + RK4 attitude propagation), use PhysicsStarImage.
"""

import numpy as np

from .sensor import SensorParams
from .psf import PSFInterface, GaussianPSF
from .star_catalog import ProjectedStars
from .image_with_meta import ImageWithMeta
from .motion_blur_psf import generate_blur_gaussian_psf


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
    a configurable point spread function. Simple motion blur is integrated
    via shift-and-add in the image plane (fast approximation).

    For physics-based motion smear (quaternion + RK4), use PhysicsStarImage.
    """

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
            wx_rad_s: angular velocity about X axis (RA direction), rad/s
            wy_rad_s: angular velocity about Y axis (Dec direction), rad/s
            wz_rad_s: angular velocity about optical axis, rad/s
            exposure_time_s: exposure duration in seconds

        Returns:
            ImageWithMeta containing the float32 image and star metadata
        """
        # Compute motion magnitude
        w_mag = np.sqrt(wx_rad_s**2 + wy_rad_s**2 + wz_rad_s**2)

        if w_mag < 1e-8 or exposure_time_s <= 0:
            # No motion - render static image
            image = self._render_static(projected_stars, sensor)
        else:
            # Motion blur via shift-and-add
            image = self._render_with_motion_blur(
                projected_stars, sensor, wx_rad_s, wy_rad_s, exposure_time_s
            )

        return ImageWithMeta(
            image=image,
            sensor=sensor,
            ra_0=ra_0,
            dec_0=dec_0,
            roll_deg=roll_deg,
            star_coords=projected_stars.pixel_coords,
            star_vmag=projected_stars.vmag,
            star_hr_id=projected_stars.hr_id,
            catalog_path=catalog_path,
        )

    def _render_static(self, projected_stars: ProjectedStars, sensor: SensorParams) -> np.ndarray:
        """Render static star image without motion blur."""
        image = np.zeros((sensor.image_size, sensor.image_size), dtype=np.float32)
        self._add_stars_to_image(image, projected_stars, sensor)
        return image

    def _render_with_motion_blur(self, projected_stars: ProjectedStars,
                                  sensor: SensorParams,
                                  wx_rad_s: float, wy_rad_s: float,
                                  exposure_time_s: float) -> np.ndarray:
        """Render star image with motion blur via per-star line-segment PSF.

        Converts angular velocity to motion trail parameters (Lxy, sina, cosa),
        then renders each star with a blurred PSF distributed along the motion
        trajectory. Aligned with draw_blur.py approach.

        @param projected_stars: stars to render
        @param sensor: sensor geometry
        @param wx_rad_s: angular velocity about X, rad/s
        @param wy_rad_s: angular velocity about Y, rad/s
        @param exposure_time_s: exposure time, seconds
        @return: motion-blurred image
        """
        # Convert angular velocity to image-plane shift
        f_mm = sensor.focal_length_mm
        pixel_size_mm = sensor.pixel_size_mm

        shift_x_mm = f_mm * np.tan(wy_rad_s * exposure_time_s)
        shift_y_mm = f_mm * np.tan(wx_rad_s * exposure_time_s)

        shift_x_px = shift_x_mm / pixel_size_mm
        shift_y_px = shift_y_mm / pixel_size_mm

        # Motion trail length and direction
        Lxy = np.sqrt(shift_x_px**2 + shift_y_px**2)

        if Lxy > 0.01:
            cosa = shift_x_px / Lxy
            sina = shift_y_px / Lxy
        else:
            cosa, sina = 1.0, 0.0
            Lxy = 0.0

        blur_sigma = self.psf.sigma

        # Render each star with blur PSF
        image = np.zeros((sensor.image_size, sensor.image_size), dtype=np.float32)
        self._add_stars_with_blur(image, projected_stars, sensor, Lxy, sina, cosa, blur_sigma)
        return image

    def _add_stars_with_blur(self, image: np.ndarray,
                              projected_stars: ProjectedStars,
                              sensor: SensorParams,
                              Lxy: float, sina: float, cosa: float,
                              blur_sigma: float) -> None:
        """Add stars with motion blur PSF to image (in-place).

        Uses generate_blur_gaussian_psf: line-segment distributed PSF
        with perpendicular Gaussian decay and endpoint fade-out.
        """
        px = projected_stars.pixel_coords[:, 0]
        py = projected_stars.pixel_coords[:, 1]
        vmag = projected_stars.vmag
        amplitudes = vmag_to_gray(vmag)

        for i in range(len(px)):
            cx = px[i] + 0.5
            cy = py[i] + 0.5
            amp = amplitudes[i]

            if Lxy > 0.01:
                psf_patch, (x_min, x_max, y_min, y_max) = generate_blur_gaussian_psf(
                    cx, cy, amp, blur_sigma, Lxy, sina, cosa, sensor.image_size
                )
            else:
                psf_patch, (x_min, x_max, y_min, y_max) = self.psf.generate(
                    cx, cy, amp, sensor.image_size
                )

            if psf_patch.size > 0 and psf_patch.max() > 0:
                image[y_min:y_max, x_min:x_max] += psf_patch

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

            x_center_pixel = int(np.floor(cx))
            y_center_pixel = int(np.floor(cy))
            x_center = x_center_pixel + 0.5
            y_center = y_center_pixel + 0.5

            psf_patch, (x_min, x_max, y_min, y_max) = self.psf.generate(
                x_center, y_center, amp, sensor.image_size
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
        projected = ProjectedStars.from_catalog(catalog_stars, sensor, ra_0, dec_0, roll_deg)
        return self.generate(projected, sensor, ra_0, dec_0, roll_deg,
                            catalog_path, wx_rad_s, wy_rad_s, wz_rad_s, exposure_time_s)
