#!/usr/bin/env python
"""StarSim video CLI - Generate continuous camera-motion frame sequences."""

import argparse
import json
import os
import sys
import yaml
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from PIL import Image
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from StarSim.cli import finalize_image_array
from StarSim.core import SAOCatalog, RandomCatalog, create_renderer
from StarSim.pipeline import Pipeline


def load_catalog(config: dict):
    catalog_cfg = config['catalog']
    starsim_dir = Path(__file__).parent
    catalog_path = starsim_dir / catalog_cfg['path']
    if catalog_cfg['type'] == 'sao':
        catalog = SAOCatalog(str(catalog_path))
    else:
        catalog = RandomCatalog(n_stars=catalog_cfg.get('n_stars', 5000))
    return catalog.load(), catalog_path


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


def angular_velocity_for_pose(video_cfg: dict, dec_deg: float) -> tuple[float, float, float]:
    """Approximate local sky rates as renderer angular velocities in rad/s."""
    motion = video_cfg.get('motion', {})
    dec_rate = motion.get('dec_rate_deg_s', 0.0)
    ra_rate = motion.get('ra_rate_deg_s', 0.0) * np.cos(np.deg2rad(dec_deg))
    roll_rate = motion.get('roll_rate_deg_s', 0.0)
    return (
        float(np.deg2rad(dec_rate)),
        float(np.deg2rad(ra_rate)),
        float(np.deg2rad(roll_rate)),
    )


def render_video_frame(i: int, config: dict, stars: np.ndarray, catalog_path: Path,
                       rng: np.random.Generator):
    video_cfg = config.get('video', {})
    fps = float(video_cfg.get('fps', 30.0))
    frame_dt = 1.0 / fps
    start_time = float(video_cfg.get('start_time_s', 0.0))
    exposure = float(video_cfg.get('exposure_time_s', frame_dt))
    simulate_motion_blur = bool(video_cfg.get('simulate_motion_blur', True))
    t_s = start_time + i * frame_dt

    renderer, sensor = create_renderer(config, rng=rng)
    pipeline = Pipeline.from_config(config)
    imaging_model = config.get('imaging_model', 'simple')

    ra, dec, roll = pose_at_time(video_cfg, t_s)
    wx_rad, wy_rad, wz_rad = angular_velocity_for_pose(video_cfg, dec)
    render_wx_rad = wx_rad if simulate_motion_blur else 0.0
    render_wy_rad = wy_rad if simulate_motion_blur else 0.0
    render_wz_rad = wz_rad if simulate_motion_blur else 0.0

    img = renderer.generate_from_catalog(
        stars, sensor,
        ra_0=ra, dec_0=dec, roll_deg=roll,
        exposure_time_s=exposure,
        catalog_path=str(catalog_path),
        wx_rad_s=render_wx_rad, wy_rad_s=render_wy_rad, wz_rad_s=render_wz_rad,
    )
    img.extra.update({'frame_id': i, 'time_s': float(t_s)})

    if imaging_model == 'physics':
        quantized = renderer.add_noise_and_quantize(img.image, sensor, exposure, rng=rng)
        img = pipeline.run(img.with_image(quantized), rng=rng)
        final_image = finalize_image_array(img.image, bit_depth=sensor.bit_depth)
    else:
        img = pipeline.run(img, rng=rng)
        final_image = finalize_image_array(img.image, bit_depth=8)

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
        'sensor': sensor.to_dict(),
        'star_count': int(img.star_count),
        'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
        'catalog_path': img.catalog_path,
        'stars': [
            {
                'x': float(c[0]),
                'y': float(c[1]),
                'id': int(hr_id),
                'catalog_id': int(hr_id),
                'hr_id': int(hr_id),
            }
            for c, hr_id in zip(
                (img.star_coords if img.star_coords is not None else []),
                (img.star_hr_id if img.star_hr_id is not None else []),
            )
        ],
    }
    return final_image, metadata


def render_video_frame_worker(args):
    i, config, stars, catalog_path, seed = args
    rng = np.random.default_rng(seed)
    final_image, metadata = render_video_frame(i, config, stars, Path(catalog_path), rng)
    return i, final_image, metadata


def generate_video(config_path, output_dir=None, num_frames=None, seed=None, verbose=True, workers=None):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    video_cfg = config.get('video', {})
    if not video_cfg:
        raise ValueError('Video config must contain a top-level video section')

    output_dir = output_dir or video_cfg.get('output_dir', './video_output')
    num_frames = int(num_frames if num_frames is not None else video_cfg.get('num_frames', 120))
    workers = int(workers if workers is not None else video_cfg.get('workers', 1))

    _, sensor = create_renderer(config)
    stars, catalog_path = load_catalog(config)
    rng = np.random.default_rng(seed)

    output_path = Path(output_dir)
    images_dir = output_path / 'images'
    jsons_dir = output_path / 'jsons'
    images_dir.mkdir(parents=True, exist_ok=True)
    jsons_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Imaging model: {config.get('imaging_model', 'simple')}")
        print(f"Video: {num_frames} frames @ {video_cfg.get('fps', 30.0)} FPS")
        print(f"Sensor: {sensor.image_size}x{sensor.image_size}, FOV={sensor.fov_deg}°")
        print(f"Loaded {len(stars)} stars from catalog")

    if workers <= 1:
        bar = tqdm(range(num_frames), desc='Generating video frames', unit='frame')
        for i in bar:
            frame_seed = rng.integers(0, 2**31)
            frame_rng = np.random.default_rng(frame_seed)
            final_image, metadata = render_video_frame(i, config, stars, catalog_path, frame_rng)
            Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')
            with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            bar.set_postfix({'star_count': metadata['star_count']})
    else:
        if verbose:
            print(f"Using {workers} parallel workers")

        work_items = []
        for i in range(num_frames):
            frame_seed = rng.integers(0, 2**31)
            work_items.append((i, config, stars, str(catalog_path), frame_seed))

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(render_video_frame_worker, item): item[0] for item in work_items}
            bar = tqdm(as_completed(futures), total=num_frames,
                       desc='Generating video frames', unit='frame')
            for future in bar:
                i, final_image, metadata = future.result()
                Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')
                with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                    json.dump(metadata, f, indent=2)
                bar.set_postfix({'star_count': metadata['star_count']})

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

    if not os.path.exists(config_path):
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
