"""Sensor parameters dataclass."""

from dataclasses import dataclass, field
from numbers import Integral
import numpy as np


@dataclass
class SensorParams:
    """Sensor intrinsic parameters and derived values.

    All linear dimensions are in millimeters unless noted.
    Pixel dimensions are in pixels.

    pixel_size_mm is derived: sensor_size_mm / image_size
    where sensor_size_mm = 2 * focal_length_mm * tan(fov_deg / 2)
    """
    image_size: int = 256
    focal_length_mm: float = 50.0
    fov_deg: float = 8.0

    # derived (computed on init)
    sensor_size_mm: float = field(init=False)
    pixel_size_mm: float = field(init=False)
    pixel_size_um: float = field(init=False)
    scale_factor: float = field(init=False)  # pixels per mm

    def __post_init__(self):
        if not isinstance(self.image_size, Integral) or self.image_size <= 0:
            raise ValueError('image_size must be a positive integer')
        if not 0 < self.fov_deg < 180 or not np.isfinite(self.focal_length_mm) or self.focal_length_mm <= 0:
            raise ValueError('camera requires 0 < fov_deg < 180 and positive focal length')
        # sensor_size = 2 * f * tan(fov_rad / 2)
        fov_rad = np.deg2rad(self.fov_deg)
        self.sensor_size_mm = 2 * self.focal_length_mm * np.tan(fov_rad / 2.0)
        # pixel size = sensor_size / image_size (in mm)
        self.pixel_size_mm = self.sensor_size_mm / self.image_size
        self.pixel_size_um = self.pixel_size_mm * 1000.0
        # pixels per mm = image_size / sensor_size_mm
        self.scale_factor = self.image_size / self.sensor_size_mm

    def angular_to_pixel(self, angular_deg: float) -> float:
        """Convert angular distance (degrees) to pixel shift.

        For small angles: pixel_shift ≈ f * tan(omega) / pixel_size
        """
        omega_rad = np.deg2rad(angular_deg)
        shift_mm = self.focal_length_mm * np.tan(omega_rad)
        return shift_mm / self.pixel_size_mm

    def to_dict(self) -> dict:
        return {
            'image_size': self.image_size,
            'focal_length_mm': self.focal_length_mm,
            'fov_deg': self.fov_deg,
            'sensor_size_mm': self.sensor_size_mm,
            'pixel_size_um': self.pixel_size_um,
            'scale_factor': self.scale_factor,
        }
