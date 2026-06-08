"""Physics-based sensor parameters for realistic star image simulation.

Extends SensorParams with optical and detector physics parameters
needed for photon flux calculations and noise modeling.
"""

from dataclasses import dataclass, field
import numpy as np

from .sensor import SensorParams


@dataclass
class PhysicsSensorParams(SensorParams):
    """Sensor parameters including physics-based optical and detector properties.

    Inherits geometry from SensorParams (image_size, focal_length_mm, fov_deg).
    Adds optical efficiency, quantum efficiency, detector noise, and ADC parameters.

    All linear dimensions in mm unless noted.
    """
    # Optical parameters
    aperture_radius_mm: float = 16.0       # aperture radius (mm)
    optical_efficiency: float = 0.8        # optical transmission factor (epsilon)
    quantum_efficiency: float = 0.3        # sensor quantum efficiency (Q)
    v_bandwidth_um: float = 0.089        # V-band FWHM bandwidth (μm)

    # Detector parameters
    fwc_electrons: float = 8500.0         # full well capacity (electrons)
    bit_depth: int = 8                    # ADC bit depth
    dark_current_eps: float = 340.0       # dark current (electrons/pixel/second)
    read_noise_electrons: float = 283.0   # read noise sigma (electrons)

    # PSF and motion
    sigma_psf: float = 0.85               # Gaussian PSF radius (pixels)
    sub_frame_dt_s: float = 0.005         # sub-frame timestep for motion integration (s)

    # Derived (computed on init)
    aperture_area_m2: float = field(init=False)   # aperture area (m^2)
    c_speed: float = field(init=False)            # speed of light (m/s)

    def __post_init__(self):
        super().__post_init__()
        # Aperture area in m^2: A = π * r² (r in mm, convert to m)
        self.aperture_area_m2 = np.pi * (self.aperture_radius_mm / 1000.0) ** 2
        self.c_speed = 299792458.0  # m/s

    def v_band_photon_rate(self, vmag: np.ndarray) -> np.ndarray:
        """Compute V-band photon arrival rate per pixel.

        Uses Merline & Howell (1995) formula:
        e_v = 1.085356e11 * 10^(-mag/2.5) ph/s/m²/μm

        Then: n_avg = e_v * A * epsilon * E * delta_lambda
        where E=1.0 (no airmass extinction correction for simplicity)

        @param vmag: visual magnitude (scalar or array)
        @return: photon arrival rate (ph/s) at sensor per star
        """
        e_v = 1.085356e11 * 10.0 ** (-vmag / 2.5)  # ph/s/m²/μm
        n_avg = e_v * self.aperture_area_m2 * self.optical_efficiency * self.v_bandwidth_um
        return n_avg

    def electrons_from_photons(self, photons: np.ndarray) -> np.ndarray:
        """Convert photon counts to electron counts using quantum efficiency."""
        return photons * self.quantum_efficiency

    def adc_counts(self, electrons: np.ndarray, rng: np.random.Generator = None,
                   dither: bool = True) -> np.ndarray:
        """Convert electron counts to ADC digital counts.

        Saturation at FWC, dithered quantization to bit depth.
        Uses uniform dithering to reduce quantization artifacts.
        """
        if rng is None:
            rng = np.random.default_rng()
        n_levels = 2 ** self.bit_depth - 1  # e.g., 255 for 8-bit
        step_size = self.fwc_electrons / n_levels  # electrons per count

        if dither:
            # Add dithering noise before quantization (reduces quantization artifacts)
            dither_noise = rng.uniform(-0.5 * step_size, 0.5 * step_size, electrons.shape)
            electrons = electrons + dither_noise

        # Clip to full well capacity
        clipped = np.clip(electrons, 0, self.fwc_electrons)

        # Quantize
        counts = np.floor(clipped * n_levels / self.fwc_electrons)

        dtype = np.uint8 if self.bit_depth <= 8 else np.uint16
        return counts.astype(dtype)

    def dark_noise_electrons(self, exposure_time_s: float, rng: np.random.Generator = None) -> np.ndarray:
        """Generate dark noise per pixel for given exposure.

        Dark current: dark_current_eps * exposure_time (electrons)
        Read noise: read_noise_electrons * uniform(0,1)
        """
        if rng is None:
            rng = np.random.default_rng()
        dark = self.dark_current_eps * exposure_time_s
        read = self.read_noise_electrons * rng.random()
        return dark + read

    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update({
            'aperture_radius_mm': self.aperture_radius_mm,
            'optical_efficiency': self.optical_efficiency,
            'quantum_efficiency': self.quantum_efficiency,
            'v_bandwidth_um': self.v_bandwidth_um,
            'fwc_electrons': self.fwc_electrons,
            'bit_depth': self.bit_depth,
            'dark_current_eps': self.dark_current_eps,
            'read_noise_electrons': self.read_noise_electrons,
            'sigma_psf': self.sigma_psf,
            'sub_frame_dt_s': self.sub_frame_dt_s,
        })
        return d
