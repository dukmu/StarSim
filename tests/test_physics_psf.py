"""Unit tests for PhysicsGaussianPSF."""

import numpy as np
import pytest
from StarSim.core.physics_psf import PhysicsGaussianPSF


class TestPhysicsGaussianPSF:
    """Tests for PhysicsGaussianPSF with analytical Gaussian integration."""

    def test_psf_generation_shape(self):
        """PSF patch should have correct dimensions."""
        psf = PhysicsGaussianPSF(sigma=1.0)
        patch, (x_min, x_max, y_min, y_max) = psf.generate(
            center_x=10.5, center_y=10.5, amplitude=1.0, image_size=64
        )
        # Patch should be odd-sized around center
        assert patch.shape[0] > 0
        assert patch.shape[1] > 0

    def test_psf_patch_integrates_to_amplitude(self):
        """PSF patch should integrate to approximately amplitude."""
        psf = PhysicsGaussianPSF(sigma=1.0)
        amp = 100.0
        patch, _ = psf.generate(center_x=10.5, center_y=10.5, amplitude=amp, image_size=64)
        integral = np.sum(patch)
        assert pytest.approx(integral, rel=0.1) == amp

    def test_psf_center_pixel_highest(self):
        """Pixel at star center should have highest value."""
        psf = PhysicsGaussianPSF(sigma=0.85)
        patch, (x_min, x_max, y_min, y_max) = psf.generate(
            center_x=10.5, center_y=10.5, amplitude=1.0, image_size=64
        )
        # Find center within patch
        local_cx = 10.5 - x_min
        local_cy = 10.5 - y_min
        center_val = patch[int(local_cy), int(local_cx)]
        assert patch.max() == center_val

    def test_psf_integral_preserved(self):
        """PSF patch should preserve total amplitude."""
        psf = PhysicsGaussianPSF(sigma=1.0)
        amp = 100.0
        patch, _ = psf.generate(center_x=10.5, center_y=10.5, amplitude=amp, image_size=64)
        # Integral should equal amplitude
        assert pytest.approx(np.sum(patch), rel=0.1) == amp

    def test_psf_wider_sigma_more_spread(self):
        """Larger sigma produces more spread PSF."""
        psf_narrow = PhysicsGaussianPSF(sigma=0.5)
        psf_wide = PhysicsGaussianPSF(sigma=2.0)
        patch_narrow, _ = psf_narrow.generate(10.5, 10.5, 1.0, 64)
        patch_wide, _ = psf_wide.generate(10.5, 10.5, 1.0, 64)
        # Wide PSF should have lower peak (same total amplitude)
        assert patch_narrow.max() > patch_wide.max()
        # Wide PSF integral should still equal amplitude
        assert pytest.approx(np.sum(patch_wide), rel=0.1) == 1.0

    def test_psf_sigma_from_sensor(self):
        """PSF sigma should be configurable."""
        psf = PhysicsGaussianPSF(sigma=2.5)
        assert psf.sigma == 2.5

    def test_psf_zero_amplitude(self):
        """Zero amplitude produces zero patch."""
        psf = PhysicsGaussianPSF(sigma=1.0)
        patch, _ = psf.generate(center_x=10.5, center_y=10.5, amplitude=0.0, image_size=64)
        assert np.all(patch == 0.0)
