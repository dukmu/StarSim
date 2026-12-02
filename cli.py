#!/usr/bin/env python
"""StarSim CLI - Generate simulated star images with configurable noise pipeline.

Example usage:
    python cli.py --output-dir ./output --num-images 100 --config config/simple_realistic.yaml
    python cli.py --output-dir ./output --num-images 50 --seed 42
    python cli.py --output-dir ./output --num-images 100 --workers 8
"""

import argparse
import sys
import json
import yaml
from pathlib import Path
from functools import partial
from itertools import islice
from PIL import Image
import numpy as np
from tqdm import tqdm
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from StarSim.core import create_renderer
from StarSim.core.configuration import load_config, still_exposure_range, still_motion_config
from StarSim.core.star_catalog import load_catalog
from StarSim.pipeline import Pipeline
from StarSim.core.fits_writer import write_fits, adu_preview


def finalize_image_array(image: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Return an image array in ADC/count scale with a storage dtype."""
    if np.issubdtype(image.dtype, np.integer):
        return image

    max_value = 2 ** bit_depth - 1
    dtype = np.uint8 if bit_depth <= 8 else np.uint16
    return np.clip(image, 0, max_value).astype(dtype)


def random_camera_pose(pose_cfg, rng):
    """Sample random camera pose (ra, dec, roll only).

    A fixed pose can be pinned by giving a range whose bounds are equal, e.g.
    ``ra_range: [142.34, 142.34]``, which is what the frame-by-frame comparison
    against another simulator needs.
    """
    ra = rng.uniform(*pose_cfg.get('ra_range', [0.0, 360.0]))
    dec = rng.uniform(*pose_cfg.get('dec_range', [-85.0, 85.0]))
    roll = rng.uniform(*pose_cfg.get('roll_range', [0.0, 360.0]))
    return ra, dec, roll


def pose_override_from(args):
    """Pose given explicitly on the command line, or None to sample it."""
    if getattr(args, "pose", None):
        ra, dec, roll = (float(v) for v in args.pose)
        return ra, dec, roll
    return None


def sample_motion(config, rng):
    pose = config.get('camera_pose', {})
    defaults = tuple(float(pose.get(f'w{axis}_rad_s', 0.0)) for axis in 'xyz')
    motion = still_motion_config(config)
    if motion is None:
        return defaults
    p = motion.get('p', 1.0)
    if p < 1.0 and rng.random() >= p:
        return (0.0, 0.0, 0.0)
    limits = ((-0.035, 0.035), (-0.035, 0.035), (-0.005, 0.005))
    return tuple(rng.uniform(*motion.get(f'w{axis}_rad_range', default))
                 for axis, default in zip('xyz', limits))


def detector_output(img, renderer, imaging_model, exposure, pipeline, rng):
    bit_depth = 8
    if imaging_model == 'physics':
        sensor = img.sensor
        img.extra['exposure_time_s'] = exposure
        img = pipeline.run(img, rng=rng, stage='pre_adc')
        image = renderer.add_noise_and_quantize(img.image, sensor, exposure, rng=rng)
        img = img.with_image(image)
        bit_depth = sensor.bit_depth
    img = pipeline.run(img, rng=rng)
    return finalize_image_array(img.image, bit_depth)


def star_labels(img):
    if img.star_coords is None:
        return []
    labels = [{'x': float(x), 'y': float(y)} for x, y in img.star_coords]
    if img.star_hr_id is not None:
        for label, source_id in zip(labels, img.star_hr_id):
            label['catalog_id'] = source_id if isinstance(source_id, str) else str(int(source_id))
    if (trails := img.extra.get('star_trails')) is not None:
        for label, samples in zip(labels, trails):
            for name, xy in zip(('start_xy', 'mid_xy', 'end_xy'), samples):
                label[name] = xy.tolist() if np.isfinite(xy).all() else None
    return labels


def _init_frame_worker(worker):
    global _frame_worker
    _frame_worker = worker


def _run_frame_job(job):
    return _frame_worker(job)


def frame_results(worker, work_items, workers):
    """Send the catalog once per process and bound the in-flight frame count."""
    if workers == 1:
        yield from map(worker, work_items)
        return
    jobs = iter(work_items)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_frame_worker,
                             initargs=(worker,)) as executor:
        pending = {executor.submit(_run_frame_job, job) for job in islice(jobs, 2 * workers)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                job = next(jobs, None)
                if job is not None:
                    pending.add(executor.submit(_run_frame_job, job))


def generate_one_image(job, *, config, stars, catalog_path, pipeline, pose):
    """Worker function to generate a single image."""
    i, seed = job
    rng = np.random.default_rng(seed)
    renderer, sensor = create_renderer(config, rng=rng)
    model = config.get('imaging_model', 'simple')
    ra, dec, roll = pose if pose is not None else random_camera_pose(config.get('camera_pose', {}), rng)
    exposure = rng.uniform(*still_exposure_range(config))
    wx, wy, wz = sample_motion(config, rng)

    img = renderer.generate_from_catalog(
        stars, sensor, ra_0=ra, dec_0=dec, roll_deg=roll, exposure_time_s=exposure,
        catalog_path=str(catalog_path) if catalog_path is not None else None,
        wx_rad_s=wx, wy_rad_s=wy, wz_rad_s=wz)
    final_image = detector_output(img, renderer, model, exposure, pipeline, rng)
    metadata = {
        'image_id': i,
        'imaging_model': model,
        'camera_pose': {
            'ra_deg': float(ra), 'dec_deg': float(dec), 'roll_deg': float(roll),
            'time': config.get('camera_pose', {}).get('time', '2023-05-01T00:00:00'),
            'exposure_time_s': float(exposure),
            'wx_rad_s': float(wx), 'wy_rad_s': float(wy), 'wz_rad_s': float(wz),
        },
        'sensor': dict(sensor.to_dict(), sigma_psf=renderer.psf.sigma),
        'star_count': img.star_count,
        'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
        'catalog_path': img.catalog_path,
        'catalog_namespace': config['catalog'].get('namespace'),
        'star_position_reference': img.extra.get('star_position_reference', 'instantaneous'),
        'sub_exposures': img.extra.get('sub_exposures', 1),
        'stars': star_labels(img),
    }

    return i, final_image, metadata


def _save_frame(final_image, metadata, i, images_dir, fits_dir, prev_dir, compress):
    """Write the raw ADC image and any configured derived products."""
    name = f'{i:05d}'
    Image.fromarray(final_image).save(images_dir / f'{name}.png', compress_level=compress)
    sensor = metadata['sensor']
    physics = metadata['imaging_model'] == 'physics'
    bias, gain = sensor.get('bias_adu', 0.0), sensor.get('gain_e_per_adu', 1.0)
    if fits_dir is not None:
        data = final_image
        if physics:
            data = final_image.astype(np.float32)
            data -= bias
            data *= gain
        write_fits(fits_dir / f'{name}.fits', data, metadata)
    if prev_dir is not None:
        preview = adu_preview(final_image, bias, gain) if physics else final_image
        Image.fromarray(preview).save(prev_dir / f'{name}.png', compress_level=compress)


def generate_images(config_path, output_dir, num_images, seed=None, verbose=True, workers=1, pose=None):
    """Generate num_images star images and save to output_dir.

    Args:
        workers: number of parallel workers (default 1 = sequential)
    """
    # Load config
    config = load_config(config_path)
    if workers < 1 or num_images < 1:
        raise ValueError('workers and num_images must be positive')
    if pose is not None and (not np.isfinite(pose).all() or not -90 <= pose[1] <= 90):
        raise ValueError('pose must be finite with declination between -90 and 90 degrees')

    # Create sensor just for verbose printing
    _, sensor = create_renderer(config)

    if verbose:
        imaging_model = config.get('imaging_model', 'simple')
        print(f"Imaging model: {imaging_model}")
        print(f"Sensor: {sensor.image_size}x{sensor.image_size}, "
              f"FOV={sensor.fov_deg}°, f={sensor.focal_length_mm}mm, "
                f"pixel={sensor.pixel_size_mm:.4f}mm")
        if imaging_model == 'physics' and sensor.aperture_radius_mm > 0:
            print(f"Optics: f/{sensor.focal_length_mm / (2 * sensor.aperture_radius_mm):.1f}")

    stars, catalog_path = load_catalog(config, seed)
    if verbose:
        print(f"Loaded {len(stars)} stars from catalog")

    # Build noise pipeline from config
    pipeline = Pipeline.from_config(config)
    if verbose:
        print(f"Pipeline: {[c.get_config()['type'] for c in pipeline._components]}")

    # Output directories
    output_path = Path(output_dir)
    images_dir = output_path / 'images'
    jsons_dir = output_path / 'jsons'
    images_dir.mkdir(parents=True, exist_ok=True)
    jsons_dir.mkdir(parents=True, exist_ok=True)
    output_cfg = config.get('output', {})
    fits_dir = output_path / 'fits' if output_cfg.get('fits', True) else None
    prev_dir = output_path / 'preview' if output_cfg.get('preview', True) else None
    for directory in (fits_dir, prev_dir):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
    compress = output_cfg.get('png_compress_level', 1)

    rng = np.random.default_rng(seed)
    jobs = ((i, rng.integers(0, 2**31)) for i in range(num_images))
    worker = partial(generate_one_image, config=config, stars=stars, catalog_path=catalog_path,
                     pipeline=pipeline, pose=pose)
    frames = frame_results(worker, jobs, workers)
    with tqdm(frames, total=num_images, desc='Generating images', unit='image', disable=not verbose) as bar:
        for i, final_image, metadata in bar:
            _save_frame(final_image, metadata, i, images_dir, fits_dir, prev_dir, compress)
            with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            bar.set_postfix(star_count=metadata['star_count'])

    # Save global config used
    with open(output_path / 'config_used.yaml', 'w') as f:
        yaml.dump(config, f)


def main():
    parser = argparse.ArgumentParser(
        description='StarSim CLI - Generate simulated star images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --output-dir ./output --num-images 100
  %(prog)s --output-dir ./output --num-images 50 --seed 42
  %(prog)s --output-dir ./output --num-images 100 --workers 8
        """
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='./starsim_output',
        help='Output directory (default: ./starsim_output)'
    )
    parser.add_argument(
        '--num-images', '-n',
        type=int,
        default=10,
        help='Number of images to generate (default: 10)'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        default=None,
        help='Path to config YAML (default: config/default.yaml if present, else config/simple_realistic.yaml)'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress progress output'
    )
    parser.add_argument(
        '--pose',
        type=float, nargs=3, metavar=('RA', 'DEC', 'ROLL'),
        default=None,
        help='Fixed camera pose in degrees (ra dec roll). Overrides camera_pose ranges.'
    )
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=1,
        help='Number of parallel workers (default: 1, sequential)'
    )

    args = parser.parse_args()

    # Resolve config path
    if args.config:
        config_path = args.config
    else:
        starSim_dir = Path(__file__).parent
        config_path = starSim_dir / 'config' / 'default.yaml'
        if not config_path.exists():
            config_path = starSim_dir / 'config' / 'simple_realistic.yaml'

    if not Path(config_path).is_file():
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    generate_images(
        config_path=config_path,
        output_dir=args.output_dir,
        num_images=args.num_images,
        seed=args.seed,
        verbose=not args.quiet,
        workers=args.workers,
        pose=pose_override_from(args),
    )


if __name__ == '__main__':
    main()
