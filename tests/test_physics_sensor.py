"""Unit tests for PhysicsSensorParams."""

import numpy as np
import pytest
from StarSim.core.physics_sensor import PhysicsSensorParams
from StarSim.core.sensor import SensorParams


class TestPhysicsSensorParams:
    """Tests for PhysicsSensorParams class."""

    def test_inherits_from_sensor_params(self):
        """PhysicsSensorParams should inherit geometry from SensorParams."""
        ps = PhysicsSensorParams(image_size=1024, focal_length_mm=50.0, fov_deg=15.0)
        assert ps.image_size == 1024
        assert ps.focal_length_mm == 50.0
        assert ps.fov_deg == 15.0

    def test_aperture_area_derived(self):
        """Aperture area should be computed from aperture_radius_mm."""
        ps = PhysicsSensorParams(aperture_radius_mm=16.0)
        expected = np.pi * (0.016) ** 2  # m^2
        assert pytest.approx(ps.aperture_area_m2, rel=1e-12) == expected

    def test_v_band_photon_rate_vmag5(self):
        """V-band photon rate for mag 5 star."""
        ps = PhysicsSensorParams()
        rate = ps.v_band_photon_rate(5.0)
        # For mag 5: e_v = 1.085356e11 * 10^(-5/2.5) = 1.085356e9 ph/s/m²/μm
        # n_avg = e_v * A * eps * delta_lambda
        e_v = 1.085356e9  # ph/s/m²/μm for mag 5
        aperture_area = ps.aperture_area_m2  # π * (0.016)^2 = 0.000804 m²
        expected = e_v * aperture_area * ps.optical_efficiency * ps.v_bandwidth_um
        assert pytest.approx(rate, rel=1e-6) == expected

    def test_v_band_photon_rate_fainter(self):
        """V-band photon rate decreases with magnitude."""
        ps = PhysicsSensorParams()
        rate_5 = ps.v_band_photon_rate(5.0)
        rate_10 = ps.v_band_photon_rate(10.0)
        # 5 mag difference = 100x less flux
        assert rate_10 < rate_5
        assert pytest.approx(rate_5 / rate_10, rel=0.01) == 100.0

    def test_electrons_from_photons(self):
        """Photons to electrons conversion uses QE."""
        ps = PhysicsSensorParams(quantum_efficiency=0.5)
        electrons = ps.electrons_from_photons(100.0)
        assert electrons == 50.0

    def test_adc_counts_no_saturation(self):
        """ADC conversion: electrons below FWC quantizes correctly."""
        ps = PhysicsSensorParams(fwc_electrons=8500, bit_depth=8)
        electrons = np.array([0.0, 4250.0, 8500.0])
        counts = ps.adc_counts(electrons, dither=False)
        expected = np.array([0, 127, 255], dtype=np.uint8)
        assert np.all(counts == expected)

    def test_adc_counts_saturation(self):
        """ADC conversion: electrons above FWC saturate."""
        ps = PhysicsSensorParams(fwc_electrons=8500, bit_depth=8)
        electrons = np.array([10000.0, 20000.0])
        counts = ps.adc_counts(electrons, dither=False)
        assert counts[0] == 255
        assert counts[1] == 255

    def test_adc_counts_dtype(self):
        """ADC conversion uses a dtype that can hold the configured bit depth."""
        ps = PhysicsSensorParams(fwc_electrons=8500, bit_depth=12)
        electrons = np.array([4250.0])
        counts = ps.adc_counts(electrons, dither=False)
        assert counts.dtype == np.uint16
        assert counts[0] == 2047

    def test_dark_noise_electrons(self):
        """Dark noise includes dark current and read noise."""
        ps = PhysicsSensorParams(dark_current_eps=340.0, read_noise_electrons=283.0)
        noise = ps.dark_noise_electrons(0.1, (50_000,), np.random.default_rng(13))
        assert noise.mean() == pytest.approx(34, abs=5)
        assert noise.var() == pytest.approx(34 + 283**2, rel=0.03)

    def test_to_dict(self):
        """to_dict includes all physics params."""
        ps = PhysicsSensorParams(image_size=2048, quantum_efficiency=0.3)
        d = ps.to_dict()
        assert 'quantum_efficiency' in d
        assert d['quantum_efficiency'] == 0.3
        assert 'fwc_electrons' in d
        assert 'sigma_psf' in d
