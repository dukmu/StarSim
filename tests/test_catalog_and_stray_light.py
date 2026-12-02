import gzip

import numpy as np
import pytest

from StarSim.core import ImageWithMeta, PhysicsSensorParams, SensorParams, load_catalog
from StarSim.noise.simplenoise import SmoothStrayLightNoise
from StarSim.pipeline import Pipeline


def test_native_sao_hip_and_gaia_load_with_exact_ids(tmp_path):
    line = list(' ' * 204)
    for a, b, value in ((0, 6, '   321'), (80, 84, ' 4.3'),
                        (183, 193, '0.50000000'), (193, 204, '-0.30000000')):
        line[a:b] = value
    sao = tmp_path / 'sao.dat.gz'
    with gzip.open(sao, 'wt') as f:
        f.write(''.join(line) + '\n')
    hip = tmp_path / 'hip_main.dat'
    hip.write_text('H|42| | | |5.2| | |123.0|-13.0|\n')
    gaia = tmp_path / 'gaia.csv'
    gaia.write_text('source_id,ra,dec,phot_g_mean_mag\n633612622422763777,123,-13,5.2\n')
    for kind, path, source_id in [('sao', sao, '321'), ('hip', hip, '42'),
                                  ('gaia', gaia, '633612622422763777')]:
        stars, _ = load_catalog({'catalog': dict(type=kind, path=path)})
        assert stars.shape == (1, 4)
        assert stars[0, 3] == source_id
    stars, _ = load_catalog({'catalog': dict(type='sao', path=sao)})
    np.testing.assert_allclose(np.asarray(stars[0, :2], float), np.rad2deg([.5, -.3]))


def test_stray_light_profiles_are_geometrically_distinct():
    size = 101
    img = ImageWithMeta(np.zeros((size, size), np.float32), SensorParams(image_size=size))
    opts = dict(max_intensity=100, sigma_ratio=.2, center_start=(.5, .5))
    gaussian, limb, ghost = [SmoothStrayLightNoise(**opts, profile=name).invoke(img).image
                             for name in ('gaussian', 'limb', 'ghost')]
    assert gaussian[50, 50] > gaussian[50, 70]
    assert limb[50, 70] == pytest.approx(100) and limb[50, 30] < 40
    assert ghost[50, 70] > 95 and ghost[50, 50] < .01


def test_pre_adc_stray_light_scales_and_adds_shot_noise():
    cfg = {'imaging_model': 'physics', 'noise_chain': [
        dict(type='smooth_stray_light', stage='pre_adc', profile='limb',
             center_start=(0, .5), max_intensity=500)]}
    pipe = Pipeline.from_config(cfg)
    size = 100
    img = ImageWithMeta(np.zeros((size, size), np.float32),
                        PhysicsSensorParams(image_size=size), extra={'exposure_time_s': .2})
    assert pipe.run(img).image.max() == 0
    light = pipe.run(img, rng=np.random.default_rng(7), stage='pre_adc').image
    assert light.mean() == pytest.approx(100, abs=.5)
    assert light.var() == pytest.approx(100, abs=5)
    img.extra['exposure_time_s'] = 0
    assert pipe.run(img, rng=np.random.default_rng(7), stage='pre_adc').image.max() == 0
    with pytest.raises(ValueError, match='Unknown noise'):
        Pipeline.from_config({'noise_chain': [{'type': 'stray_ligth'}]})


def test_physics_without_stochastic_noise_is_seed_independent():
    from StarSim.core import create_renderer
    from StarSim.cli import detector_output

    config = {'imaging_model': 'physics', 'sensor': {'image_size': 64},
              'physics': dict(shot_noise=False, adc_dither=False, dark_current_eps=10,
                              read_noise_electrons=0, zeropoint_mag=16),
              'noise_chain': [dict(type='smooth_stray_light', stage='pre_adc', max_intensity=300)]}
    catalog = np.array([[0, 0, 4, 1], [1, 2, 3, 2]])
    pipeline = Pipeline.from_config(config)
    for roll_rate in (0, .3):
        frames = []
        for seed in (21, 22):
            rng = np.random.default_rng(seed)
            renderer, sensor = create_renderer(config, rng)
            image = renderer.generate_from_catalog(catalog, sensor, exposure_time_s=.4, wz_rad_s=roll_rate)
            frames.append(detector_output(image, renderer, 'physics', .4, pipeline, rng))
        np.testing.assert_array_equal(*frames)
        assert frames[0].max() > frames[0].min()
