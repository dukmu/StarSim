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

    # Bias (offset) level added before quantisation, in ADC counts. A real
    # camera never digitises around zero: without a bias, the lower half of the
    # read-noise Gaussian would be clipped at 0 and the noise would acquire a
    # positive bias, so the pedestal has to exist for zero-mean read noise to
    # survive the ADC. 0 reproduces the old clip-at-zero behaviour.
    bias_adu: float = 0.0

    # Optional explicit conversion gain in e-/ADU. When set (> 0) it replaces
    # the implicit `fwc_electrons / (2**bit_depth - 1)`, which is what a real
    # camera's gain is set by (the output amplifier, not the full well). Leaving
    # it at 0 keeps the old derived behaviour, so existing configs are unchanged.
    gain_e_per_adu: float = 0.0
    zeropoint_mag: float | None = None     # magnitude for 1 detected electron/s
    shot_noise: bool = True
    adc_dither: bool = True

    # Derived (computed on init)
    aperture_area_m2: float = field(init=False)   # aperture area (m^2)
    c_speed: float = field(init=False)            # speed of light (m/s)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.bit_depth, (int, np.integer)) or not 1 <= self.bit_depth <= 16:
            raise ValueError('bit_depth must be an integer between 1 and 16')
        if not isinstance(self.shot_noise, bool) or not isinstance(self.adc_dither, bool):
            raise ValueError('shot_noise and adc_dither must be booleans')
        if not 0 <= self.quantum_efficiency <= 1 or not 0 <= self.optical_efficiency <= 1:
            raise ValueError('optical and quantum efficiencies must be between 0 and 1')
        positive = (self.fwc_electrons, self.sigma_psf, self.sub_frame_dt_s)
        nonnegative = (self.aperture_radius_mm, self.v_bandwidth_um, self.gain_e_per_adu,
                       self.read_noise_electrons, self.dark_current_eps)
        if (not np.isfinite((*positive, *nonnegative, self.bias_adu)).all()
                or min(positive) <= 0 or min(nonnegative) < 0
                or (self.zeropoint_mag is not None and not np.isfinite(self.zeropoint_mag))):
            raise ValueError('Invalid detector, PSF, or exposure sampling parameter')
        # Aperture area in m^2: A = π * r² (r in mm, convert to m)
        self.aperture_area_m2 = np.pi * (self.aperture_radius_mm / 1000.0) ** 2
        self.c_speed = 299792458.0  # m/s

    def v_band_photon_rate(self, vmag: np.ndarray) -> np.ndarray:
        """Compute V-band photon arrival rate at the sensor per source.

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
        """Convert expected photon counts to expected electron counts."""
        return photons * self.quantum_efficiency

    def detected_electron_rate(self, magnitude):
        """Expected detected electrons per second per source."""
        if self.zeropoint_mag is not None:
            return 10.0 ** (0.4 * (self.zeropoint_mag - magnitude))
        return self.electrons_from_photons(self.v_band_photon_rate(magnitude))

    @property
    def electrons_per_adu(self) -> float:
        """Conversion gain in e-/ADU.

        Uses the explicit `gain_e_per_adu` when it is set, else falls back to
        `fwc_electrons / (2**bit_depth - 1)`.
        """
        if self.gain_e_per_adu > 0:
            return self.gain_e_per_adu
        return self.fwc_electrons / (2 ** self.bit_depth - 1)

    def adc_counts(self, electrons: np.ndarray, rng: np.random.Generator = None,
                   dither: bool = True, *, clip_full_well: bool = True) -> np.ndarray:
        """Convert electron counts to ADC digital counts.

        Adds the bias level, saturates at full well, and quantises to the
        configured bit depth with uniform dithering.

        Set clip_full_well=False when charge was already clipped before read noise.
        Dither uses rounding to nearest for an unbiased ADC transfer.
        """
        if rng is None:
            rng = np.random.default_rng()
        n_levels = 2 ** self.bit_depth - 1  # e.g., 255 for 8-bit
        step_size = self.electrons_per_adu

        if clip_full_well:
            electrons = np.minimum(electrons, self.fwc_electrons)
        if dither:
            # Add dithering noise before quantization (reduces quantization artifacts)
            counts = rng.uniform(-0.5 * step_size, 0.5 * step_size, electrons.shape)
            counts += electrons
        else:
            counts = np.array(electrons, dtype=np.result_type(electrons, np.float32), copy=True)
        if self.gain_e_per_adu > 0:
            counts /= step_size
        else:
            counts /= self.fwc_electrons
            counts *= n_levels
        counts += self.bias_adu
        if dither:
            counts += 0.5
        np.floor(counts, out=counts)
        np.clip(counts, 0, n_levels, out=counts)

        dtype = np.uint8 if self.bit_depth <= 8 else np.uint16
        return counts.astype(dtype)

    def dark_noise_electrons(self, exposure_time_s: float, shape=None,
                             rng: np.random.Generator = None) -> np.ndarray:
        """Generate dark and read noise, in electrons.

        Dark current is a Poisson process: mean ``dark_current_eps * t``, so it
        contributes both a pedestal and shot noise. Read noise is zero-mean
        Gaussian with sigma ``read_noise_electrons``.

        The previous version drew read noise as ``read_noise_electrons *
        uniform(0, 1)``, which is not a read-noise model: it has mean RN/2 and
        sigma RN/sqrt(12), so a configured 283 e- produced 141 e- of pedestal
        and only 82 e- RMS, with no negative tail.
        """
        if rng is None:
            rng = np.random.default_rng()
        dark_mean = self.dark_current_eps * exposure_time_s
        dark = rng.poisson(dark_mean, shape) if self.shot_noise and dark_mean > 0 else dark_mean
        read = rng.normal(0.0, self.read_noise_electrons, shape)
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
            # 这两个决定 ADU <-> 电子数换算，必须落盘，否则下游无法还原
            'bias_adu': self.bias_adu,
            'gain_e_per_adu': self.electrons_per_adu,
            'zeropoint_mag': self.zeropoint_mag,
            'shot_noise': self.shot_noise,
            'adc_dither': self.adc_dither,
        })
        return d
