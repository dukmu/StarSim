#!/usr/bin/env python
"""StarSim CLI - Generate simulated star images with configurable noise pipeline.

Example usage:
    python cli.py --output-dir ./output --num-images 100 --config config/default.yaml
    python cli.py --output-dir ./output --num-images 50 --seed 42
    python cli.py --output-dir ./output --num-images 10 --no-noise
"""

import argparse
import os
import sys
import json
import yaml
from pathlib import Path
from PIL import Image
import numpy as np
import tqdm
# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from StarSim.core import (
    SAOCatalog, RandomCatalog, create_renderer
)
from StarSim.pipeline import Pipeline


def random_camera_pose(pose_cfg, rng):
    """Sample random camera pose with unified angular velocity in rad/s."""
    ra = rng.uniform(*pose_cfg['ra_range'])
    dec = rng.uniform(*pose_cfg['dec_range'])
    roll = rng.uniform(*pose_cfg.get('roll_range', [0.0, 360.0]))
    # Unified angular velocity parameters (rad/s) - same for simple and physics
    wx_rad = rng.uniform(*pose_cfg.get('wx_rad_range', [-0.035, 0.035]))
    wy_rad = rng.uniform(*pose_cfg.get('wy_rad_range', [-0.035, 0.035]))
    wz_rad = rng.uniform(*pose_cfg.get('wz_rad_range', [-0.005, 0.005]))
    exposure = rng.uniform(*pose_cfg['exposure_time_range'])
    return ra, dec, roll, wx_rad, wy_rad, wz_rad, exposure


def generate_images(config_path, output_dir, num_images, seed=None, verbose=True):
    """Generate num_images star images and save to output_dir."""

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    catalog_cfg = config['catalog']
    pose_cfg = config['camera_pose']

    # Create renderer and sensor based on imaging_model
    renderer, sensor = create_renderer(config)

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

    # Build noise pipeline from config (no motion_blur - now integrated into renderer)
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

    bar = tqdm.tqdm(range(num_images), desc='Generating images', unit='image')
    for i in bar:
        # Sample camera pose
        ra, dec, roll, wx_rad, wy_rad, wz_rad, exposure = random_camera_pose(pose_cfg, rng)

        # Render base image → ImageWithMeta (motion blur integrated into rendering)
        img = renderer.generate_from_catalog(
            stars, sensor,
            ra_0=ra, dec_0=dec, roll_deg=roll,
            exposure_time_s=exposure,
            catalog_path=str(catalog_path),
            wx_rad_s=wx_rad, wy_rad_s=wy_rad, wz_rad_s=wz_rad
        )

        # Apply noise pipeline (Gaussian, SaltPepper, StrayLight - no motion blur)
        img = pipeline.run(img)

        # Physics model: quantize electron counts to ADC uint8
        if imaging_model == 'physics':
            img.image = renderer.add_noise_and_quantize(
                img.image, sensor, exposure
            )

        # Clip and convert to uint8 for saving
        final_image = np.clip(img.image, 0, 255).astype(np.uint8)

        # Save image
        Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')

        # Save metadata JSON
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
            'star_coords': img.star_coords.tolist() if img.star_coords is not None else [],
            'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
            'catalog_path': img.catalog_path,
        }

        with open(jsons_dir / f'{i:05d}.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # show star count
        bar.set_postfix({'star_count': img.star_count})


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
  %(prog)s --output-dir ./output --num-images 20 --config my_config.yaml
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

    args = parser.parse_args()

    # Resolve config path
    if args.config:
        config_path = args.config
    else:
        starSim_dir = Path(__file__).parent
        config_path = starSim_dir / 'config' / 'default.yaml'
        if not config_path.exists():
            config_path = Path(__file__).parent.parent / 'StarSim' / 'config' / 'default.yaml'

    if not os.path.exists(config_path):
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)

    generate_images(
        config_path=config_path,
        output_dir=args.output_dir,
        num_images=args.num_images,
        seed=args.seed,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
