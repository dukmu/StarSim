#!/usr/bin/env python
"""StarSim CLI - Generate simulated star images with configurable noise pipeline.

Example usage:
    python cli.py --output-dir ./output --num-images 100 --config config/default.yaml
    python cli.py --output-dir ./output --num-images 50 --seed 42
    python cli.py --output-dir ./output --num-images 10 --no-noise
    python cli.py --output-dir ./output --num-images 100 --workers 8
"""

import argparse
import os
import sys
import json
import yaml
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from StarSim.core import (
    SAOCatalog, RandomCatalog, create_renderer
)
from StarSim.pipeline import Pipeline


def finalize_image_array(image: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Return an image array in ADC/count scale with a storage dtype."""
    if np.issubdtype(image.dtype, np.integer):
        return image

    max_value = 2 ** bit_depth - 1
    dtype = np.uint8 if bit_depth <= 8 else np.uint16
    return np.clip(image, 0, max_value).astype(dtype)


def random_camera_pose(pose_cfg, rng):
    """Sample random camera pose (ra, dec, roll only)."""
    ra = rng.uniform(*pose_cfg['ra_range'])
    dec = rng.uniform(*pose_cfg['dec_range'])
    roll = rng.uniform(*pose_cfg.get('roll_range', [0.0, 360.0]))
    return ra, dec, roll


def generate_one_image(args):
    """Worker function to generate a single image (runs in separate process)."""
    (i, config, stars, catalog_path, seed) = args
    from StarSim.core import create_renderer
    from StarSim.pipeline import Pipeline

    rng = np.random.default_rng(seed)
    pose_cfg = config['camera_pose']
    catalog_cfg = config['catalog']

    # Create renderer and sensor (each process creates its own)
    renderer, sensor = create_renderer(config, rng=rng)
    pipeline = Pipeline.from_config(config)
    imaging_model = config.get('imaging_model', 'simple')

    # Sample camera pose (ra, dec, roll only)
    ra, dec, roll = random_camera_pose(pose_cfg, rng)

    # Sample exposure from physics config
    physics_cfg = config.get('physics', {})
    exposure = rng.uniform(*physics_cfg.get('exposure_time_range', [0.5, 1.0]))

    # Sample angular velocity from noise_chain motion_blur config
    noise_chain = config.get('noise_chain', [])
    motion_blur_cfg = next((item for item in noise_chain if item.get('type') == 'motion_blur'), None)
    if motion_blur_cfg:
        p = motion_blur_cfg.get('p', 1.0)
        if p >= 1.0 or rng.random() < p:
            wx_rad = rng.uniform(*motion_blur_cfg.get('wx_rad_range', [-0.035, 0.035]))
            wy_rad = rng.uniform(*motion_blur_cfg.get('wy_rad_range', [-0.035, 0.035]))
            wz_rad = rng.uniform(*motion_blur_cfg.get('wz_rad_range', [-0.005, 0.005]))
        else:
            wx_rad = 0.0
            wy_rad = 0.0
            wz_rad = 0.0
    else:
        wx_rad = 0.0
        wy_rad = 0.0
        wz_rad = 0.0

    # Render
    img = renderer.generate_from_catalog(
        stars, sensor,
        ra_0=ra, dec_0=dec, roll_deg=roll,
        exposure_time_s=exposure,
        catalog_path=str(catalog_path),
        wx_rad_s=wx_rad, wy_rad_s=wy_rad, wz_rad_s=wz_rad
    )

    # Physics model: quantize first, then apply noise pipeline
    if imaging_model == 'physics':
        # Quantize electron counts to ADC counts (with dark/read/ADC noise)
        quantized = renderer.add_noise_and_quantize(img.image, sensor, exposure, rng=rng)
        # Apply gaussian/salt_pepper/stray_light in quantized count scale
        img_for_noise = img.with_image(quantized)
        img = pipeline.run(img_for_noise, rng=rng)
        final_image = finalize_image_array(img.image, bit_depth=sensor.bit_depth)
    else:
        # Simple model: apply noise pipeline directly to rendered image
        img = pipeline.run(img, rng=rng)
        final_image = finalize_image_array(img.image, bit_depth=8)

    metadata = {
        'image_id': i,
        'imaging_model': imaging_model,
        'camera_pose': {
            'ra_deg': float(ra),
            'dec_deg': float(dec),
            'roll_deg': float(roll),
            'exposure_time_s': float(exposure),
            'wx_rad_s': float(wx_rad),
            'wy_rad_s': float(wy_rad),
            'wz_rad_s': float(wz_rad),
        },
        'sensor': sensor.to_dict(),
        'star_count': int(img.star_count),
        'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
        'catalog_path': img.catalog_path,
        # For dataset.py compatibility
        'stars': [{'x': float(c[0]), 'y': float(c[1])} for c in (img.star_coords if img.star_coords is not None else [])],
    }

    return i, final_image, metadata


def generate_images(config_path, output_dir, num_images, seed=None, verbose=True, workers=1):
    """Generate num_images star images and save to output_dir.

    Args:
        workers: number of parallel workers (default 1 = sequential)
    """
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    catalog_cfg = config['catalog']

    # Create sensor just for verbose printing
    _, sensor = create_renderer(config)

    if verbose:
        imaging_model = config.get('imaging_model', 'simple')
        print(f"Imaging model: {imaging_model}")
        f_number = sensor.focal_length_mm / (sensor.pixel_size_mm * sensor.image_size)
        print(f"Sensor: {sensor.image_size}x{sensor.image_size}, "
              f"FOV={sensor.fov_deg}°, f={sensor.focal_length_mm}mm, "
                f"f/{f_number:.1f}, pixel={sensor.pixel_size_mm:.4}mm")

    # Initialize catalog
    starSim_dir = Path(__file__).parent
    catalog_path = starSim_dir / catalog_cfg['path']
    if catalog_cfg['type'] == 'sao':
        catalog = SAOCatalog(str(catalog_path))
    else:
        catalog = RandomCatalog(n_stars=5000)

    stars = catalog.load()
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

    rng = np.random.default_rng(seed)
    imaging_model = config.get('imaging_model', 'simple')

    if workers <= 1:
        # Sequential mode
        bar = tqdm(range(num_images), desc='Generating images', unit='image')
        for i in bar:
            seed_i = rng.integers(0, 2**31)
            i, final_image, metadata = generate_one_image(
                (i, config, stars, str(catalog_path), seed_i)
            )
            Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')
            with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            bar.set_postfix({'star_count': metadata['star_count']})
    else:
        # Parallel mode
        if verbose:
            print(f"Using {workers} parallel workers")

        # Prepare work items
        work_items = []
        for i in range(num_images):
            work_seed = rng.integers(0, 2**31)
            work_items.append((i, config, stars, str(catalog_path), work_seed))

        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(generate_one_image, item): item[0] for item in work_items}
            bar = tqdm(as_completed(futures), total=num_images, desc='Generating images', unit='image')

            for future in bar:
                i, final_image, metadata = future.result()
                Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')
                with open(jsons_dir / f'{i:05d}.json', 'w') as f:
                    json.dump(metadata, f, indent=2)
                bar.set_postfix({'star_count': metadata['star_count']})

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
        help='Path to config YAML (default: config/default.yaml)'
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

    if not os.path.exists(config_path):
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    generate_images(
        config_path=config_path,
        output_dir=args.output_dir,
        num_images=args.num_images,
        seed=args.seed,
        verbose=not args.quiet,
        workers=args.workers
    )


if __name__ == '__main__':
    main()
