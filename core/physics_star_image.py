"""Electron-count rendering with Gaussian pixel integrals and shutter motion."""

import numpy as np

from .physics_psf import PhysicsGaussianPSF
from .physics_sensor import PhysicsSensorParams
from .star_catalog import ProjectedStars
from .image_with_meta import ImageWithMeta
from .motion import exposure_catalog, integrate_exposure, motion_active


class PhysicsStarImage:
    """Render stars in electrons, then apply detector noise and the ADC."""

    def __init__(self, physics_sensor: PhysicsSensorParams = None, sigma: float = 0.85, rng: np.random.Generator = None):
        self.physics_sensor = physics_sensor or PhysicsSensorParams()
        self.psf = PhysicsGaussianPSF(sigma=sigma)
        self.rng = rng or np.random.default_rng()

    def generate(self, projected_stars: ProjectedStars,
                 physics_sensor: PhysicsSensorParams,
                 ra_0: float = 0.0, dec_0: float = 0.0,
                 roll_deg: float = 0.0,
                 exposure_time_s: float = 0.1,
                 catalog_path: str = None,
                 wx_rad_s: float = 0.0, wy_rad_s: float = 0.0,
                 wz_rad_s: float = 0.0) -> ImageWithMeta:
        """Render physics-based star image with optional motion blur.

        @param projected_stars: ProjectedStars with pixel coords and vmag
        @param physics_sensor: PhysicsSensorParams with optical/detector params
        @param ra_0, dec_0: optical axis center (degrees)
        @param roll_deg: rotation about optical axis (degrees)
        @param exposure_time_s: exposure time in seconds
        @param catalog_path: optional catalog path for metadata
        @param wx_rad_s: angular velocity about X (rad/s)
        @param wy_rad_s: angular velocity about Y (rad/s)
        @param wz_rad_s: angular velocity about optical axis (rad/s)
        @return: ImageWithMeta with electron-count image
        """
        pose = (ra_0, dec_0, roll_deg)
        omega = (wx_rad_s, wy_rad_s, wz_rad_s)
        visible = slice(None)
        coords = projected_stars.pixel_coords
        extra = {}
        if motion_active(omega, exposure_time_s):
            amplitudes = physics_sensor.detected_electron_rate(projected_stars.vmag) * exposure_time_s
            image, visible, coords, extra = integrate_exposure(
                projected_stars, physics_sensor, self.psf, pose, omega, exposure_time_s,
                amplitudes, max_dt=physics_sensor.sub_frame_dt_s)
            # Independent Poisson draws add in expectation. Sample once per lit pixel.
            if physics_sensor.shot_noise:
                lit = image > 0
                image[lit] = self.rng.poisson(image[lit])
        else:
            image = self._render_static(projected_stars, physics_sensor, exposure_time_s)

        return ImageWithMeta(
            image=image, sensor=physics_sensor, ra_0=ra_0, dec_0=dec_0, roll_deg=roll_deg,
            star_coords=coords, star_vmag=projected_stars.vmag[visible],
            star_hr_id=projected_stars.hr_id[visible], catalog_path=catalog_path, extra=extra,
        )

    def _render_static(self, projected_stars: ProjectedStars,
                       physics_sensor: PhysicsSensorParams,
                       exposure_time_s: float) -> np.ndarray:
        """Render static star image without motion blur."""
        image = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                         dtype=np.float32)
        self._render_stars_to_image(image, projected_stars, physics_sensor, exposure_time_s)
        return image

    def _render_stars_to_image(self, image, projected_stars, physics_sensor, exposure_time_s):
        rates = physics_sensor.detected_electron_rate(projected_stars.vmag)
        for (cx, cy), rate in zip(projected_stars.pixel_coords, rates):
            patch, (x0, x1, y0, y1) = self.psf.generate(cx + 0.5, cy + 0.5, 1.0,
                                                        physics_sensor.image_size)
            if patch.size:
                expected = rate * (patch * exposure_time_s)
                image[y0:y1, x0:x1] += self.rng.poisson(expected) if physics_sensor.shot_noise else expected

    def generate_from_catalog(self, catalog_stars: np.ndarray,
                              physics_sensor: PhysicsSensorParams,
                              ra_0: float = 0.0, dec_0: float = 0.0,
                              roll_deg: float = 0.0,
                              exposure_time_s: float = 0.1,
                              catalog_path: str = None,
                              wx_rad_s: float = 0.0, wy_rad_s: float = 0.0,
                              wz_rad_s: float = 0.0) -> ImageWithMeta:
        """Convenience: project catalog stars then render physics image.

        @param catalog_stars: (N, 4) array [ra_deg, dec_deg, vmag, hr_id]
        @param physics_sensor: PhysicsSensorParams instance
        @param ra_0, dec_0: optical axis center (degrees)
        @param roll_deg: rotation about optical axis (degrees)
        @param exposure_time_s: exposure time in seconds
        @param catalog_path: optional catalog path
        @param wx_rad_s: angular velocity about X (rad/s)
        @param wy_rad_s: angular velocity about Y (rad/s)
        @param wz_rad_s: angular velocity about optical axis (rad/s)
        @return: ImageWithMeta with electron-count image
        """
        projected = exposure_catalog(catalog_stars, physics_sensor, (ra_0, dec_0, roll_deg),
                                     (wx_rad_s, wy_rad_s, wz_rad_s), exposure_time_s, self.psf)
        return self.generate(projected, physics_sensor, ra_0, dec_0,
                             roll_deg, exposure_time_s, catalog_path,
                             wx_rad_s, wy_rad_s, wz_rad_s)

    def add_noise_and_quantize(self, image: np.ndarray,
                               physics_sensor: PhysicsSensorParams,
                               exposure_time_s: float = 0.1,
                               rng: np.random.Generator = None) -> np.ndarray:
        """Add dark current, read noise, and ADC quantization.

        @param image: electron-count image (float)
        @param physics_sensor: PhysicsSensorParams
        @param exposure_time_s: exposure time in seconds
        @param rng: random number generator (optional)
        @return: quantized ADC counts (uint8)
        """
        rng = rng if rng is not None else self.rng
        h, w = image.shape
        dtype = np.uint8 if physics_sensor.bit_depth <= 8 else np.uint16
        out = np.empty((h, w), dtype=dtype)
        dark_mean = physics_sensor.dark_current_eps * exposure_time_s
        chunk_rows = 512

        for y0 in range(0, h, chunk_rows):
            y1 = min(h, y0 + chunk_rows)
            chunk = image[y0:y1].astype(np.float32, copy=False)
            # Poisson dark (pedestal + shot noise) plus zero-mean Gaussian read noise.
            dark = dark_mean
            if physics_sensor.shot_noise and dark_mean > 0:
                dark = rng.poisson(dark_mean, chunk.shape).astype(np.float32)
            charge = np.minimum(chunk + dark, physics_sensor.fwc_electrons)
            if physics_sensor.read_noise_electrons > 0:
                read = rng.normal(0.0, physics_sensor.read_noise_electrons, chunk.shape)
                charge += read.astype(np.float32)
            out[y0:y1] = physics_sensor.adc_counts(charge, rng=rng, clip_full_well=False,
                                                  dither=physics_sensor.adc_dither)

        return out

    def to_dict(self) -> dict:
        return {
            'type': 'PhysicsStarImage',
            'sigma_psf': self.psf.sigma,
        }
