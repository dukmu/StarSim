"""Physics-based star image generation with realistic photon statistics.

Implements the full physics pipeline from CNNStarDetectCentroid:
- V-band photon flux from visual magnitude
- Analytical Gaussian PSF integration per pixel
- Poisson-distributed photon shot noise
- Dark current and read noise
- ADC quantization
- Integrated physics motion blur via quaternion + RK4 attitude propagation

Reference: Tjorven et al., "An Accurate and Efficient Gaussian Fit Centroiding
Algorithm for Star Trackers," J. Astronautical Sciences, 2014.
"""

import numpy as np

from .sensor import SensorParams
from .physics_psf import PhysicsGaussianPSF
from .physics_sensor import PhysicsSensorParams
from .star_catalog import ProjectedStars
from .image_with_meta import ImageWithMeta
from .attitude import q_to_a, rk4_kin


class PhysicsStarImage:
    """Generates star images using physics-based photon flux model.

    Models the full optical chain:
    1. V-band photon flux from magnitude (Merline & Howell 1995)
    2. Aperture area and optical efficiency throughput
    3. Gaussian PSF with analytical pixel integration
    4. Poisson-distributed photon arrival
    5. Quantum efficiency conversion (photons → electrons)
    6. Integrated motion blur via quaternion + RK4 attitude propagation
    7. Dark current and read noise (applied post-rendering)
    8. ADC quantization (applied post-rendering)

    Motion blur is integrated into rendering: each sub-frame is rendered at
    the current spacecraft attitude, accumulated, then the quaternion is
    propagated via RK4. This matches CNNStarDetectCentroid's approach.
    """

    def __init__(self, physics_sensor: PhysicsSensorParams = None, sigma: float = 0.85):
        self.physics_sensor = physics_sensor or PhysicsSensorParams()
        self.psf = PhysicsGaussianPSF(sigma=sigma)
        self.rng = np.random.default_rng()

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
        w_mag = np.sqrt(wx_rad_s**2 + wy_rad_s**2 + wz_rad_s**2)

        if w_mag < 1e-8 or exposure_time_s <= 0:
            # No motion - render static image
            image = self._render_static(projected_stars, physics_sensor, exposure_time_s)
        else:
            # Motion blur via quaternion + RK4
            image = self._render_with_motion_blur(
                projected_stars, physics_sensor, ra_0, dec_0, roll_deg,
                wx_rad_s, wy_rad_s, wz_rad_s, exposure_time_s
            )

        return ImageWithMeta(
            image=image,
            sensor=physics_sensor,
            ra_0=ra_0,
            dec_0=dec_0,
            roll_deg=roll_deg,
            star_coords=projected_stars.pixel_coords,
            star_vmag=projected_stars.vmag,
            star_hr_id=projected_stars.hr_id,
            catalog_path=catalog_path,
        )

    def _render_static(self, projected_stars: ProjectedStars,
                       physics_sensor: PhysicsSensorParams,
                       exposure_time_s: float) -> np.ndarray:
        """Render static star image without motion blur."""
        image = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                         dtype=np.float64)
        self._render_stars_to_image(image, projected_stars, physics_sensor, exposure_time_s)
        return image

    def _render_with_motion_blur(self, projected_stars: ProjectedStars,
                                   physics_sensor: PhysicsSensorParams,
                                   ra_0: float, dec_0: float, roll_deg: float,
                                   wx_rad_s: float, wy_rad_s: float,
                                   wz_rad_s: float, exposure_time_s: float) -> np.ndarray:
        """Render star image with physics motion blur.

        Breaks exposure into sub-frames. Each sub-frame:
        1. Compute rotation matrix from current quaternion
        2. Reproject stars using the rotation matrix
        3. Render sub-frame using photon flux model
        4. Accumulate and propagate quaternion via RK4

        @return: motion-blurred electron-count image (averaged over sub-frames)
        """
        w = np.array([wx_rad_s, wy_rad_s, wz_rad_s])
        n_subframes = max(2, int(exposure_time_s / physics_sensor.sub_frame_dt_s))
        dt = exposure_time_s / n_subframes

        # Initial quaternion (identity = no rotation from reference)
        q = np.array([0.0, 0.0, 0.0, 1.0])

        accumulated = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                              dtype=np.float64)

        for _ in range(n_subframes):
            # Compute rotation matrix for current quaternion
            A_BI = q_to_a(q)

            # Reproject stars at current attitude
            current_stars = projected_stars.reproject(
                A_BI, physics_sensor, ra_0, dec_0, roll_deg
            )

            # Render sub-frame
            sub_image = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                                dtype=np.float64)
            self._render_stars_to_image(sub_image, current_stars, physics_sensor, dt)
            accumulated += sub_image

            # Propagate quaternion via RK4
            q = rk4_kin(dt, w, q, 'quat')

        return accumulated

    def _render_stars_to_image(self, image: np.ndarray,
                               projected_stars: ProjectedStars,
                               physics_sensor: PhysicsSensorParams,
                               exposure_time_s: float) -> None:
        """Render star PSF contributions to image array (in-place).

        Uses photon flux model with Poisson shot noise.
        """
        if projected_stars.inertial_vectors is None or len(projected_stars.inertial_vectors) == 0:
            # Fallback: use pixel coords
            px = projected_stars.pixel_coords[:, 0]
            py = projected_stars.pixel_coords[:, 1]
            vmag = projected_stars.vmag
        else:
            px = projected_stars.pixel_coords[:, 0]
            py = projected_stars.pixel_coords[:, 1]
            vmag = projected_stars.vmag

        for i in range(len(px)):
            cx = px[i]
            cy = py[i]
            mag = vmag[i]

            # V-band photon arrival rate at sensor (ph/s)
            n_avg = physics_sensor.v_band_photon_rate(mag)

            # Per-pixel: integrate Gaussian PSF and scale by exposure
            psf_patch, (x_min, x_max, y_min, y_max) = self.psf.generate(
                cx + 0.5, cy + 0.5, 1.0, physics_sensor.image_size
            )

            if psf_patch.size > 0 and psf_patch.max() > 0:
                # Average photon rate per pixel = n_avg * PSF fraction
                n_avg_per_pixel = n_avg * psf_patch * exposure_time_s

                # Poisson-distributed photon arrival
                photons = self.rng.poisson(n_avg_per_pixel)

                # Convert to electrons
                electrons = physics_sensor.electrons_from_photons(photons)

                image[y_min:y_max, x_min:x_max] += electrons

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
        projected = ProjectedStars.from_catalog(
            catalog_stars, physics_sensor, ra_0, dec_0, roll_deg
        )
        return self.generate(projected, physics_sensor, ra_0, dec_0,
                             roll_deg, exposure_time_s, catalog_path,
                             wx_rad_s, wy_rad_s, wz_rad_s)

    def add_noise_and_quantize(self, image: np.ndarray,
                               physics_sensor: PhysicsSensorParams,
                               exposure_time_s: float = 0.1) -> np.ndarray:
        """Add dark current, read noise, and ADC quantization.

        @param image: electron-count image (float)
        @param physics_sensor: PhysicsSensorParams
        @param exposure_time_s: exposure time in seconds
        @return: quantized ADC counts (uint8)
        """
        h, w = image.shape
        noise = np.array([
            physics_sensor.dark_noise_electrons(exposure_time_s)
            for _ in range(h * w)
        ]).reshape(h, w)

        noisy_electrons = image + noise

        return physics_sensor.adc_counts(noisy_electrons)

    def to_dict(self) -> dict:
        return {
            'type': 'PhysicsStarImage',
            'sigma_psf': self.psf.sigma,
        }
