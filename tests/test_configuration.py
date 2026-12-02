from pathlib import Path

import numpy as np
import pytest
import yaml

from StarSim.core import create_renderer
from StarSim.core.configuration import load_config, still_exposure_range, still_motion_config
from StarSim.core.fits_writer import adu_preview, to_preview
from StarSim.pipeline import Pipeline


def test_presets_use_the_shared_contract():
    presets = Path(__file__).resolve().parents[1] / 'config'
    for path in sorted(presets.glob('*.yaml')):
        config = load_config(path, video=path.name.startswith('video_'))
        create_renderer(config)
        Pipeline.from_config(config)


def test_legacy_and_current_exposure_keys_map_to_same_values(tmp_path):
    path = tmp_path / 'legacy.yaml'
    config = {'catalog': {'type': 'random'}, 'physics': {'exposure_time_range': [.25, .25]},
              'noise_chain': [{'type': 'motion_blur', 'wy_rad_range': [.1, .1]}]}
    path.write_text(yaml.safe_dump(config))
    assert still_exposure_range(load_config(path)) == [.25, .25]
    assert still_motion_config(load_config(path))['wy_rad_range'] == [.1, .1]
    config['camera_pose'] = {'exposure_time_range_s': [.5, .5]}
    config['motion_blur'] = config.pop('noise_chain')[0]
    config['motion_blur'].pop('type')
    path.write_text(yaml.safe_dump(config))
    assert still_exposure_range(load_config(path)) == [.5, .5]
    assert still_motion_config(load_config(path))['wy_rad_range'] == [.1, .1]
    config['camera_pose']['exposure_time_range_s'] = [.5, .1]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='ascending'):
        load_config(path)


@pytest.mark.parametrize('dtype,bias,gain', [(np.uint8, 64, 14.3), (np.uint16, 32768, 2.0)])
def test_adu_preview_preserves_original_asinh_mapping(dtype, bias, gain):
    rng = np.random.default_rng(7)
    samples = rng.integers(0, np.iinfo(dtype).max + 1, size=(520, 32), dtype=dtype)
    electrons = (samples.astype(np.float32) - bias) * gain
    np.testing.assert_array_equal(adu_preview(samples, bias, gain), to_preview(electrons))
