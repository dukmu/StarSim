"""YAML contract shared by the still-image and video commands."""

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import yaml


POSE_KEYS = ('ra_range', 'dec_range', 'roll_range', 'time', 'exposure_time_range_s',
             'exposure_time_range', 'wx_rad_s', 'wy_rad_s', 'wz_rad_s')
MOTION_KEYS = ('p', 'wx_rad_range', 'wy_rad_range', 'wz_rad_range')
VIDEO_KEYS = ('output_dir', 'num_frames', 'workers', 'fps', 'exposure_time_s',
              'start_time_s', 'simulate_motion_blur', 'initial_pose', 'motion')


def mapping(value, name, keys):
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be a mapping')
    unknown = value.keys() - keys
    if unknown:
        raise ValueError(f'{name} has unknown keys: {", ".join(sorted(map(str, unknown)))}')
    return value


def number(value, name, *, minimum=None, maximum=None, integer=False):
    if (isinstance(value, bool) or not isinstance(value, int if integer else Real)
            or not isfinite(value) or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} is outside its supported range or numeric type')
    return value


def span(value, name, **limits):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} must contain two numbers')
    low, high = (number(v, name, **limits) for v in value)
    if low > high:
        raise ValueError(f'{name} must be in ascending order')


def still_exposure_range(config):
    pose = config.get('camera_pose', {})
    return pose.get('exposure_time_range_s', config.get('physics', {}).get(
        'exposure_time_range', pose.get('exposure_time_range', (0.5, 1.0))))


def still_motion_config(config):
    if 'motion_blur' in config:
        return config['motion_blur']
    return next((item for item in config.get('noise_chain', [])
                 if item['type'].lower() == 'motion_blur'), None)


def load_config(path, *, video=False):
    with open(path, encoding='utf-8') as source:
        config = yaml.safe_load(source)
    mapping(config, 'config',
            ('imaging_model', 'catalog', 'sensor', 'psf', 'physics', 'camera_pose',
             'motion_blur', 'video', 'noise_chain', 'output'))
    output = mapping(config.get('output', {}), 'output', ('png_compress_level', 'fits', 'preview'))
    number(output.get('png_compress_level', 1), 'output.png_compress_level', minimum=0, maximum=9, integer=True)
    for key in ('fits', 'preview'):
        if key in output and not isinstance(output[key], bool):
            raise ValueError(f'output.{key} must be a boolean')
    mapping(config.get('sensor', {}), 'sensor', ('image_size', 'focal_length_mm', 'fov_deg'))
    mapping(config.get('psf', {}), 'psf', ('sigma',))
    physics = mapping(config.get('physics', {}), 'physics',
                      ('aperture_radius_mm', 'optical_efficiency', 'quantum_efficiency', 'v_bandwidth_um',
                       'fwc_electrons', 'bit_depth', 'dark_current_eps', 'read_noise_electrons', 'sigma_psf',
                       'sub_frame_dt_s', 'bias_adu', 'gain_e_per_adu', 'zeropoint_mag', 'exposure_time_range',
                       'shot_noise', 'adc_dither'))
    catalog = mapping(config.get('catalog'), 'catalog', ('type', 'path', 'namespace', 'max_mag', 'n_stars'))
    if not isinstance(catalog.get('type'), str) or not catalog['type']:
        raise ValueError('catalog.type must be a catalog name')
    if catalog['type'].lower() == 'random':
        number(catalog.get('n_stars', 5000), 'catalog.n_stars', minimum=1, integer=True)
    elif not isinstance(catalog.get('path'), str) or not catalog['path']:
        raise ValueError('catalog.path must name a catalog file')
    if 'max_mag' in catalog:
        number(catalog['max_mag'], 'catalog.max_mag')

    pose = mapping(config.get('camera_pose', {}), 'camera_pose', POSE_KEYS)
    for axis in ('ra', 'dec', 'roll'):
        key = f'{axis}_range'
        if key in pose:
            limits = dict(minimum=-90, maximum=90) if axis == 'dec' else {}
            span(pose[key], f'camera_pose.{key}', **limits)
    for key in ('wx_rad_s', 'wy_rad_s', 'wz_rad_s'):
        if key in pose:
            number(pose[key], f'camera_pose.{key}')
    for section, key in ((pose, 'exposure_time_range_s'), (pose, 'exposure_time_range'),
                         (physics, 'exposure_time_range')):
        if key in section:
            span(section[key], key, minimum=0)
    if 'time' in pose and not isinstance(pose['time'], str):
        raise ValueError('camera_pose.time must be a quoted timestamp')

    noise = config.get('noise_chain', [])
    if (not isinstance(noise, list) or any(not isinstance(item, Mapping)
            or not isinstance(item.get('type'), str) for item in noise)):
        raise ValueError('noise_chain must be a list of mappings with a type')
    legacy = [item for item in noise if item['type'].lower() == 'motion_blur']
    if len(legacy) + ('motion_blur' in config) > 1:
        raise ValueError('Configure motion_blur once per still-image configuration')
    if 'motion_blur' in config:
        mapping(config['motion_blur'], 'motion_blur', MOTION_KEYS)
    if legacy:
        mapping(legacy[0], 'motion_blur', (*MOTION_KEYS, 'type'))
    motion = still_motion_config(config)
    if motion is not None:
        number(motion.get('p', 1), 'motion_blur.p', minimum=0, maximum=1)
        for key in MOTION_KEYS[1:]:
            if key in motion:
                span(motion[key], f'motion_blur.{key}')

    if video and not config.get('video'):
        raise ValueError('Video config must contain a top-level video section')
    if 'video' in config:
        validate_video(mapping(config['video'], 'video', VIDEO_KEYS))
    return config


def validate_video(video):
    if number(video.get('fps', 30), 'video.fps', minimum=0) == 0:
        raise ValueError('video.fps must be positive')
    number(video.get('start_time_s', 0), 'video.start_time_s')
    if 'exposure_time_s' in video:
        number(video['exposure_time_s'], 'video.exposure_time_s', minimum=0)
    for key in ('workers', 'num_frames'):
        if key in video:
            number(video[key], f'video.{key}', minimum=1, integer=True)
    if not isinstance(video.get('simulate_motion_blur', True), bool):
        raise ValueError('video.simulate_motion_blur must be a boolean')
    pose = mapping(video.get('initial_pose', {}), 'video.initial_pose', ('ra_deg', 'dec_deg', 'roll_deg'))
    for key, value in pose.items():
        limits = dict(minimum=-90, maximum=90) if key == 'dec_deg' else {}
        number(value, f'video.initial_pose.{key}', **limits)
    rates = mapping(video.get('motion', {}), 'video.motion',
                    ('ra_rate_deg_s', 'dec_rate_deg_s', 'roll_rate_deg_s'))
    for key, value in rates.items():
        number(value, f'video.motion.{key}')
