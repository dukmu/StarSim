#!/usr/bin/env python
"""StarSim video CLI - Generate continuous camera-motion frame sequences."""

import argparse
import json
import sys
import yaml
from pathlib import Path
from functools import partial

from PIL import Image
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from StarSim.cli import frame_results, detector_output, star_labels
from StarSim.core.configuration import load_config
from StarSim.core.star_catalog import load_catalog
from StarSim.core import create_renderer
from StarSim.pipeline import Pipeline


def pose_at_time(video_cfg: dict, t_s: float) -> tuple[float, float, float]:
    initial = video_cfg.get('initial_pose', {})
    motion = video_cfg.get('motion', {})

    ra = initial.get('ra_deg', 0.0) + motion.get('ra_rate_deg_s', 0.0) * t_s
    dec = initial.get('dec_deg', 0.0) + motion.get('dec_rate_deg_s', 0.0) * t_s
    roll = initial.get('roll_deg', 0.0) + motion.get('roll_rate_deg_s', 0.0) * t_s

    ra = ra % 360.0
    dec = float(np.clip(dec, -89.999, 89.999))
    roll = roll % 360.0
    return ra, dec, roll


def angular_velocity_for_pose(video_cfg: dict, dec_deg: float, roll_deg: float = 0.0):
    """Convert the Euler pose rates to instantaneous camera-body rates."""
    motion = video_cfg.get('motion', {})
    ra_rate, dec_rate, roll_rate = np.deg2rad([
        motion.get('ra_rate_deg_s', 0.0), motion.get('dec_rate_deg_s', 0.0),
        motion.get('roll_rate_deg_s', 0.0)])
    if abs(dec_deg) >= 89.999 and np.sign(dec_deg) == np.sign(dec_rate):
        dec_rate = 0.0
    dec, roll = np.deg2rad([dec_deg, roll_deg])
    wx, wy = -dec_rate, ra_rate * np.cos(dec)
    c, s = np.cos(roll), np.sin(roll)
    return float(c * wx - s * wy), float(s * wx + c * wy), float(ra_rate * np.sin(dec) - roll_rate)


def render_video_frame(i: int, config: dict, stars: np.ndarray, catalog_path: Path,
                       rng: np.random.Generator, *, pipeline=None):
    video_cfg = config.get('video', {})
    fps = float(video_cfg.get('fps', 30.0))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('video.fps must be finite and positive')
    frame_dt = 1.0 / fps
    start_time = float(video_cfg.get('start_time_s', 0.0))
    exposure = float(video_cfg.get('exposure_time_s', frame_dt))
    simulate_motion_blur = bool(video_cfg.get('simulate_motion_blur', True))
    t_s = start_time + i * frame_dt

    renderer, sensor = create_renderer(config, rng=rng)
    if pipeline is None:
        pipeline = Pipeline.from_config(config)
    imaging_model = config.get('imaging_model', 'simple')

    ra, dec, roll = pose_at_time(video_cfg, t_s)
    wx_rad, wy_rad, wz_rad = angular_velocity_for_pose(video_cfg, dec, roll)
    render_wx_rad = wx_rad if simulate_motion_blur else 0.0
    render_wy_rad = wy_rad if simulate_motion_blur else 0.0
    render_wz_rad = wz_rad if simulate_motion_blur else 0.0

    img = renderer.generate_from_catalog(
        stars, sensor,
        ra_0=ra, dec_0=dec, roll_deg=roll,
        exposure_time_s=exposure,
        catalog_path=str(catalog_path) if catalog_path is not None else None,
        wx_rad_s=render_wx_rad, wy_rad_s=render_wy_rad, wz_rad_s=render_wz_rad,
    )
    img.extra.update({'frame_id': i, 'time_s': float(t_s)})

    final_image = detector_output(img, renderer, imaging_model, exposure, pipeline, rng)
    labels = star_labels(img)
    for label in labels:
        if 'catalog_id' in label:
            source_id = label['catalog_id']
            legacy_id = source_id
            if config['catalog']['type'].lower() in ('sao', 'hip', 'hipparcos', 'random') and source_id.isdecimal():
                legacy_id = int(source_id)
            label.update(id=legacy_id, hr_id=legacy_id)

    metadata = {
        'frame_id': i,
        'time_s': float(t_s),
        'frame_dt_s': float(frame_dt),
        'exposure_time_s': float(exposure),
        'simulate_motion_blur': bool(simulate_motion_blur),
        'imaging_model': imaging_model,
        'camera_pose': {
            'ra_deg': float(ra),
            'dec_deg': float(dec),
            'roll_deg': float(roll),
            'wx_rad_s': float(wx_rad),
            'wy_rad_s': float(wy_rad),
            'wz_rad_s': float(wz_rad),
        },
        'render_motion': {
            'wx_rad_s': float(render_wx_rad),
            'wy_rad_s': float(render_wy_rad),
            'wz_rad_s': float(render_wz_rad),
        },
        'video_motion': video_cfg.get('motion', {}),
        'sensor': dict(sensor.to_dict(), sigma_psf=renderer.psf.sigma),
        'star_count': int(img.star_count),
        'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
        'catalog_path': img.catalog_path,
        'catalog_namespace': config['catalog'].get('namespace'),
        'star_position_reference': img.extra.get('star_position_reference', 'instantaneous'),
        'sub_exposures': img.extra.get('sub_exposures', 1),
        'stars': labels,
    }
    return final_image, metadata


def render_video_frame_worker(job, *, config, stars, catalog_path, pipeline):
    i, seed = job
    rng = np.random.default_rng(seed)
    final_image, metadata = render_video_frame(i, config, stars, catalog_path, rng, pipeline=pipeline)
    return i, final_image, metadata


def generate_video(config_path, output_dir=None, num_frames=None, seed=None, verbose=True, workers=None):
    config = load_config(config_path, video=True)

    video_cfg = config['video']

    output_dir = output_dir or video_cfg.get('output_dir', './video_output')
    num_frames = int(num_frames if num_frames is not None else video_cfg.get('num_frames', 120))
    workers = int(workers if workers is not None else video_cfg.get('workers', 1))
    if workers < 1 or num_frames < 1:
        raise ValueError('workers and num_frames must be positive')

    _, sensor = create_renderer(config)
    stars, catalog_path = load_catalog(config, seed)
    pipeline = Pipeline.from_config(config)
    rng = np.random.default_rng(seed)

    output_path = Path(output_dir)
    images_dir = output_path / 'images'
    jsons_dir = output_path / 'jsons'
    images_dir.mkdir(parents=True, exist_ok=True)
    jsons_dir.mkdir(parents=True, exist_ok=True)
    compress = config.get('output', {}).get('png_compress_level', 1)

    if verbose:
        print(f"Imaging model: {config.get('imaging_model', 'simple')}")
        print(f"Video: {num_frames} frames @ {video_cfg.get('fps', 30.0)} FPS")
        print(f"Sensor: {sensor.image_size}x{sensor.image_size}, FOV={sensor.fov_deg}°")
        print(f"Loaded {len(stars)} stars from catalog")

    jobs = ((i, rng.integers(0, 2**31)) for i in range(num_frames))
    worker = partial(render_video_frame_worker, config=config, stars=stars, catalog_path=catalog_path,
                     pipeline=pipeline)
    frames = frame_results(worker, jobs, workers)
    with tqdm(frames, total=num_frames, desc='Generating video frames', unit='frame', disable=not verbose) as bar:
        for i, final_image, metadata in bar:
            Image.fromarray(final_image).save(images_dir / f'{i:05d}.png', compress_level=compress)
            with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            bar.set_postfix(star_count=metadata['star_count'])

    with open(output_path / 'config_used.yaml', 'w') as f:
        yaml.dump(config, f)


def main():
    parser = argparse.ArgumentParser(description='StarSim video frame generator')
    parser.add_argument('--config', '-c', type=str, default=None,
                        help='Path to video config YAML')
    parser.add_argument('--output-dir', '-o', type=str, default=None,
                        help='Output directory override')
    parser.add_argument('--num-frames', '-n', type=int, default=None,
                        help='Number of frames override')
    parser.add_argument('--seed', '-s', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--workers', '-w', type=int, default=None,
                        help='Number of parallel workers override')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress setup output')
    args = parser.parse_args()

    config_path = args.config
    if config_path is None:
        config_path = Path(__file__).parent / 'config' / 'video_simple.yaml'

    if not Path(config_path).is_file():
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    generate_video(
        config_path=config_path,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        seed=args.seed,
        verbose=not args.quiet,
        workers=args.workers,
    )


if __name__ == '__main__':
    main()
