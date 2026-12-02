"""Unit tests for PhysicsStarImage."""

import numpy as np
import pytest
from StarSim.core.physics_sensor import PhysicsSensorParams
from StarSim.core.physics_psf import PhysicsGaussianPSF
from StarSim.core.physics_star_image import PhysicsStarImage
from StarSim.core.star_catalog import ProjectedStars
from StarSim.core.fits_writer import write_fits


class TestPhysicsStarImage:
    """Tests for PhysicsStarImage class."""

    @pytest.fixture
    def physics_sensor(self):
        """Create a test sensor."""
        return PhysicsSensorParams(
            image_size=256,
            focal_length_mm=50.0,
            fov_deg=15.0,
            sigma_psf=0.85,
        )

    @pytest.fixture
    def renderer(self, physics_sensor):
        """Create a physics star image renderer."""
        return PhysicsStarImage(physics_sensor=physics_sensor, sigma=physics_sensor.sigma_psf)

    @pytest.fixture
    def catalog(self):
        """A few bright stars around the test boresight."""
        return np.array([[1.0, 1.0, 2.0, 1], [359.0, -2.0, 3.0, 2],
                         [4.0, -3.0, 4.0, 3]])

    def test_renderer_has_psf(self, renderer):
        """Renderer should have a PhysicsGaussianPSF."""
        assert isinstance(renderer.psf, PhysicsGaussianPSF)

    def test_renderer_has_physics_sensor(self, renderer, physics_sensor):
        """Renderer should have a PhysicsSensorParams."""
        assert isinstance(renderer.physics_sensor, PhysicsSensorParams)

    def test_fits_wcs_matches_nonzero_roll(self, tmp_path, physics_sensor, catalog):
        fits = pytest.importorskip('astropy.io.fits')
        astropy_wcs = pytest.importorskip('astropy.wcs')
        projected = ProjectedStars.from_catalog(catalog, physics_sensor, roll_deg=31.0)
        path = tmp_path / 'frame.fits'
        image = np.zeros((physics_sensor.image_size, physics_sensor.image_size))
        write_fits(path, image, {'sensor': physics_sensor.to_dict(),
                                 'camera_pose': {'roll_deg': 31.0}})
        predicted = astropy_wcs.WCS(fits.getheader(path)).all_world2pix(
            catalog[projected.indices, :2], 0)
        np.testing.assert_allclose(predicted, projected.pixel_coords, atol=1e-8)

    def test_generate_returns_image_with_meta(self, renderer, physics_sensor, catalog):
        """generate_from_catalog returns ImageWithMeta."""
        img = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.1
        )
        assert hasattr(img, 'image')
        assert hasattr(img, 'sensor')
        assert hasattr(img, 'star_coords')

    def test_generate_electrons_positive(self, renderer, physics_sensor, catalog):
        """Generated image should have positive electron counts."""
        img = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.1
        )
        assert img.image.min() >= 0.0
        assert img.image.max() > 0.0

    def test_generate_image_shape(self, renderer, physics_sensor, catalog):
        """Generated image should match sensor size."""
        img = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.1
        )
        assert img.image.shape == (physics_sensor.image_size, physics_sensor.image_size)

    def test_add_noise_and_quantize(self, renderer, physics_sensor):
        """add_noise_and_quantize converts electrons to uint8 ADC counts."""
        electrons = np.zeros((64, 64), dtype=np.float64)
        electrons[32, 32] = 5000.0  # bright pixel
        result = renderer.add_noise_and_quantize(electrons, physics_sensor, exposure_time_s=0.1)
        assert result.dtype == np.uint8
        assert result[32, 32] > 0

    def test_add_noise_and_quantize_saturation(self, renderer, physics_sensor):
        """ADC quantization saturates at FWC."""
        electrons = np.full((64, 64), 10000.0)  # above FWC of 8500
        result = renderer.add_noise_and_quantize(electrons, physics_sensor, exposure_time_s=0.1)
        assert result.max() == 255  # 8-bit saturation

    def test_zero_exposure_no_photons(self, renderer, physics_sensor, catalog):
        """Zero exposure time produces no signal."""
        img = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.0
        )
        # Only dark noise contributes
        assert img.image.max() < 1.0

    def test_longer_exposure_more_electrons(self, renderer, physics_sensor, catalog):
        """Longer exposure produces more electrons."""
        img_short = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.05
        )
        img_long = renderer.generate_from_catalog(
            catalog, physics_sensor,
            ra_0=0.0, dec_0=0.0, roll_deg=0.0,
            exposure_time_s=0.2
        )
        # Long exposure should have more total electrons
        assert img_long.image.sum() > img_short.image.sum()

    def test_to_dict(self, renderer):
        """to_dict returns renderer config."""
        d = renderer.to_dict()
        assert d['type'] == 'PhysicsStarImage'
        assert 'sigma_psf' in d
