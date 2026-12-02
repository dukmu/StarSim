import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from StarSim.core import BaseStarImage, GaussianPSF, PhysicsSensorParams, PhysicsStarImage, SensorParams
from StarSim.core.star_catalog import camera_basis, focal_pixels
from StarSim.video_cli import angular_velocity_for_pose, pose_at_time


def centroid(image):
    y, x = np.indices(image.shape)
    return np.array([(image * x).sum(), (image * y).sum()]) / image.sum()


def test_roll_about_boresight_leaves_central_star_stationary():
    sensor = PhysicsSensorParams(image_size=128, fov_deg=15, zeropoint_mag=16)
    renderer = PhysicsStarImage(sensor, rng=np.random.default_rng(21))
    image = renderer.generate_from_catalog(np.array([[142, 22, 3, 1.0]]), sensor,
                                           142, 22, 27, exposure_time_s=.25, wz_rad_s=.12)
    np.testing.assert_allclose(image.extra['star_trails'][0], np.full((3, 2), 64.), atol=1e-9)
    np.testing.assert_allclose(centroid(image.image), [64, 64], atol=.03)


@pytest.mark.parametrize('model', ['simple', 'physics'])
def test_star_entering_frame_is_rendered(model):
    sensor = PhysicsSensorParams(image_size=128, fov_deg=15, zeropoint_mag=16)
    renderer = (PhysicsStarImage(sensor, rng=np.random.default_rng(21))
                if model == 'physics' else BaseStarImage(GaussianPSF(.9)))
    f = focal_pixels(sensor.fov_deg, sensor.image_size)
    ra = np.rad2deg(np.arctan2(132 - 64, f))
    image = renderer.generate_from_catalog(np.array([[ra, 0, 3, 1.0]]), sensor,
                                           exposure_time_s=.25, wy_rad_s=.18)
    start, middle, end = image.extra['star_trails'][0]
    assert image.star_count == 1 and image.image.sum() > 0
    assert start[0] > 128 and 0 < end[0] < middle[0] < 128
    expected_x = 64 + f * np.tan(np.deg2rad(ra) - .18 * .25)
    assert end[0] == pytest.approx(expected_x)
    np.testing.assert_allclose(centroid(image.image), image.star_coords[0], atol=.15)


@pytest.mark.parametrize('omega', [(0, 0, .12), (0, .12, 0)])
def test_simple_blur_preserves_flux_and_projects_body_axes(omega):
    sensor = SensorParams(image_size=128, fov_deg=15)
    renderer = BaseStarImage(GaussianPSF(.9))
    catalog = np.array([[4, 1, 3, 1.]])
    static = renderer.generate_from_catalog(catalog, sensor)
    moving = renderer.generate_from_catalog(catalog, sensor, exposure_time_s=.25,
                                            wx_rad_s=omega[0], wy_rad_s=omega[1], wz_rad_s=omega[2])
    assert moving.image.sum() == pytest.approx(static.image.sum(), rel=.002)
    np.testing.assert_allclose(centroid(moving.image), moving.star_coords[0], atol=1e-5)
    start, _, end = moving.extra['star_trails'][0]
    if omega[2]:
        c, s = np.cos(.12 * .25), np.sin(.12 * .25)
        np.testing.assert_allclose(end - 64, np.array([[c, s], [-s, c]]) @ (start - 64))
        assert end[1] < start[1]
    else:
        assert end[0] < start[0] - 10


def test_qe_thins_poisson_electron_counts():
    sensor = PhysicsSensorParams(image_size=32, fov_deg=15, quantum_efficiency=.25)
    renderer = PhysicsStarImage(sensor, sigma=.8, rng=np.random.default_rng(21))
    catalog = np.array([[0, 0, 5, 1.]])
    electrons = np.array([renderer.generate_from_catalog(catalog, sensor, exposure_time_s=.01).image.sum()
                          for _ in range(350)])
    assert electrons.mean() == pytest.approx(sensor.detected_electron_rate(5) * .01, rel=.03)
    assert electrons.var() / electrons.mean() == pytest.approx(1., abs=.2)
    assert np.all(electrons == np.floor(electrons))


def test_video_body_rate_matches_change_of_euler_basis():
    config = {'initial_pose': {'ra_deg': 142, 'dec_deg': 52, 'roll_deg': 31},
              'motion': {'ra_rate_deg_s': 3, 'dec_rate_deg_s': 2, 'roll_rate_deg_s': 4}}
    pose = pose_at_time(config, 0)
    start = camera_basis(*pose)
    omega = np.array(angular_velocity_for_pose(config, *pose[1:]))
    dt = 1e-4
    predicted = Rotation.from_rotvec(-omega * dt).as_matrix() @ start
    np.testing.assert_allclose(predicted, camera_basis(*pose_at_time(config, dt)), atol=1e-10)
