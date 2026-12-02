"""Renderer factory for creating the appropriate star image renderer.

Selects between simple (vmag→gray) and physics-based rendering based on config.
"""

import numpy as np

from .sensor import SensorParams
from .physics_sensor import PhysicsSensorParams
from .star_image import BaseStarImage
from .physics_star_image import PhysicsStarImage
from .psf import GaussianPSF


def create_sensor(config: dict) -> SensorParams:
    """Create sensor from config dict.

    @param config: sensor section of YAML config
    @return: SensorParams (or PhysicsSensorParams if imaging_model is physics)
    """
    sensor_cfg = config.get('sensor', {})
    return SensorParams(
        image_size=sensor_cfg.get('image_size', 2048),
        focal_length_mm=sensor_cfg.get('focal_length_mm', 50.0),
        fov_deg=sensor_cfg.get('fov_deg', 15.0),
    )


def create_physics_sensor(config: dict) -> PhysicsSensorParams:
    """Create physics sensor from config dict.

    @param config: full YAML config (includes sensor and physics sections)
    @return: PhysicsSensorParams
    """
    sensor_cfg = config.get('sensor', {})
    physics_cfg = config.get('physics', {})

    physics = PhysicsSensorParams(
        image_size=sensor_cfg.get('image_size', 2048),
        focal_length_mm=sensor_cfg.get('focal_length_mm', 50.0),
        fov_deg=sensor_cfg.get('fov_deg', 15.0),
        aperture_radius_mm=physics_cfg.get('aperture_radius_mm', 16.0),
        optical_efficiency=physics_cfg.get('optical_efficiency', 0.8),
        quantum_efficiency=physics_cfg.get('quantum_efficiency', 0.3),
        v_bandwidth_um=physics_cfg.get('v_bandwidth_um', 0.089),
        fwc_electrons=physics_cfg.get('fwc_electrons', 8500.0),
        bit_depth=physics_cfg.get('bit_depth', 8),
        dark_current_eps=physics_cfg.get('dark_current_eps', 340.0),
        read_noise_electrons=physics_cfg.get('read_noise_electrons', 283.0),
        sigma_psf=physics_cfg.get('sigma_psf', 0.85),
        sub_frame_dt_s=physics_cfg.get('sub_frame_dt_s', 0.005),
        # Without this the bias silently stayed at its default of 0, so a
        # configured bias_adu in YAML was ignored and zero-mean read noise was
        # clipped at 0 (which reintroduces a positive pedestal).
        bias_adu=physics_cfg.get('bias_adu', 0.0),
        gain_e_per_adu=physics_cfg.get('gain_e_per_adu', 0.0),
        zeropoint_mag=physics_cfg.get('zeropoint_mag'),
        shot_noise=physics_cfg.get('shot_noise', True),
        adc_dither=physics_cfg.get('adc_dither', True),
    )
    return physics


def create_renderer(config: dict, rng: np.random.Generator = None):
    """Create appropriate renderer based on imaging_model config.

    @param config: full YAML config dict
    @param rng: optional random number generator for reproducibility
    @return: tuple (renderer, sensor)
        - renderer: BaseStarImage or PhysicsStarImage
        - sensor: SensorParams or PhysicsSensorParams
    """
    imaging_model = config.get('imaging_model', 'simple')

    if imaging_model == 'physics':
        sensor = create_physics_sensor(config)
        physics_cfg = config.get('physics', {})
        sigma = physics_cfg.get('sigma_psf', 0.85)  # physics uses physics.sigma_psf
        renderer = PhysicsStarImage(physics_sensor=sensor, sigma=sigma, rng=rng)
    elif imaging_model == 'simple':
        sensor = create_sensor(config)
        psf_cfg = config.get('psf', {})
        sigma = psf_cfg.get('sigma', 4.45)
        renderer = BaseStarImage(psf=GaussianPSF(sigma=sigma))
    else:
        raise ValueError(f'Unknown imaging_model: {imaging_model!r}')

    return renderer, sensor
