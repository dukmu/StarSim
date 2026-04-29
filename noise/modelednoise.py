"""Model-based noise components requiring additional parameters."""

import numpy as np
from scipy import ndimage
from .base import BaseNoise
from ..core.image_with_meta import ImageWithMeta


class MotionBlur(BaseNoise):
    """Global motion blur from optical-axis angular velocity.

    Applies motion blur using shift-and-add along the motion direction
    in the image plane (no rotation), followed by perpendicular Gaussian blur.

    Pipeline order: MotionBlur should be applied FIRST, before other noises,
    because it re-renders the star PSF as a motion streak.

    Args:
        blur_sigma: width of the Gaussian kernel perpendicular to motion direction
    """

    def __init__(self, blur_sigma: float = 1.0):
        self.blur_sigma = blur_sigma

    def invoke(self, img: ImageWithMeta, *,
               wx_deg_s: float, wy_deg_s: float, exposure_time_s: float) -> ImageWithMeta:
        """Apply global motion blur to existing image.

        Args:
            img: ImageWithMeta with image and metadata
            wx_deg_s: angular velocity in RA direction (deg/s)
            wy_deg_s: angular velocity in Dec direction (deg/s)
            exposure_time_s: exposure duration (s)

        Returns:
            ImageWithMeta with motion blur applied
        """
        sensor = img.sensor
        f_mm = sensor.focal_length_mm
        pixel_size_mm = sensor.pixel_size_mm

        wx_rad = np.deg2rad(wx_deg_s)
        wy_rad = np.deg2rad(wy_deg_s)

        shift_x_mm = f_mm * np.tan(wy_rad * exposure_time_s)
        shift_y_mm = f_mm * np.tan(wx_rad * exposure_time_s)

        shift_x_px = shift_x_mm / pixel_size_mm
        shift_y_px = shift_y_mm / pixel_size_mm

        motion_length_px = np.sqrt(shift_x_px**2 + shift_y_px**2)

        if motion_length_px < 0.3:
            return img

        image = img.image.astype(np.float32)

        # Number of samples along the motion trajectory
        n_samples = max(5, int(motion_length_px * 2))

        # Shift-and-add along motion direction (no rotation)
        blurred = np.zeros_like(image)
        for t in np.linspace(-0.5, 0.5, n_samples):
            dx = shift_x_px * t
            dy = shift_y_px * t
            shifted = ndimage.shift(image, [dy, dx], order=1, mode='constant', cval=0)
            blurred += shifted

        blurred /= n_samples

        # Add perpendicular Gaussian blur for realistic effect
        if self.blur_sigma > 0.3:
            blurred = ndimage.gaussian_filter(blurred, sigma=[self.blur_sigma, self.blur_sigma])

        return img.with_image(blurred)

    def get_config(self) -> dict:
        return {
            'type': 'MotionBlur',
            'blur_sigma': self.blur_sigma,
        }
