#!/usr/bin/env python
"""StarSim CLI - Generate simulated star images with configurable noise pipeline.

Example usage:
    python -m StarSim.cli --output-dir ./output --num-images 100 --config StarSim/config/default.yaml
    python -m StarSim.cli --output-dir ./output --num-images 50 --seed 42
    python -m StarSim.cli --output-dir ./output --num-images 10 --no-noise
"""

import argparse
import os
import sys
import json
import yaml
from pathlib import Path
from PIL import Image
import numpy as np

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from StarSim.core import (
    SensorParams, SAOCatalog, RandomCatalog, BaseStarImage, ImageWithMeta
)
from StarSim.noise import GaussianNoise, SaltPepperNoise, StrayLightNoise, MotionBlur
from StarSim.pipeline import Pipeline


def random_camera_pose(ra_range, dec_range, wx_range, wy_range,
                       exposure_range, roll_range, rng):
    """Sample random camera pose and motion parameters."""
    ra = rng.uniform(*ra_range)
    dec = rng.uniform(*dec_range)
    wx = rng.uniform(*wx_range)
    wy = rng.uniform(*wy_range)
    exposure = rng.uniform(*exposure_range)
    roll = rng.uniform(*roll_range)
    return ra, dec, wx, wy, exposure, roll


def build_pipeline(config, enable_motion_blur=True):
    """Build noise pipeline from config dict.

    MotionBlur is always placed first (before other noises) because it
    re-renders the star image with line-segment PSF.
    """
    pipe = Pipeline()
    chain = config.get('noise_chain', [])

    # First pass: add MotionBlur first if present
    for item in chain:
        noise_type = item.get('type', '').lower()
        if noise_type == 'motion_blur' and enable_motion_blur:
            params = {k: v for k, v in item.items() if k != 'type'}
            pipe.add(MotionBlur(**params))

    # Second pass: add all other noises
    for item in chain:
        noise_type = item.get('type', '').lower()
        params = {k: v for k, v in item.items() if k != 'type'}

        if noise_type == 'motion_blur':
            continue  # already added
        elif noise_type == 'gaussian':
            pipe.add(GaussianNoise(**params))
        elif noise_type == 'salt_pepper':
            pipe.add(SaltPepperNoise(**params))
        elif noise_type == 'stray_light':
            pipe.add(StrayLightNoise(**params))
        else:
            print(f"Warning: unknown noise type '{noise_type}', skipping")

    return pipe


def generate_images(config_path, output_dir, num_images, seed=None,
                    enable_noise=True, enable_motion_blur=True, verbose=True):
    """Generate num_images star images and save to output_dir."""

    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    sensor_cfg = config['sensor']
    catalog_cfg = config['catalog']
    pose_cfg = config['camera_pose']
    psf_cfg = config.get('psf', {})

    # Initialize sensor
    sensor = SensorParams(
        image_size=sensor_cfg['image_size'],
        focal_length_mm=sensor_cfg['focal_length_mm'],
        fov_deg=sensor_cfg['fov_deg'],
    )

    # Initialize catalog
    # Resolve catalog path relative to StarSim package root
    starSim_dir = Path(__file__).parent
    catalog_path = starSim_dir / catalog_cfg['path']
    if catalog_cfg['type'] == 'sao':
        catalog = SAOCatalog(str(catalog_path))
    else:
        catalog = RandomCatalog(n_stars=5000)

    stars = catalog.load()
    if verbose:
        print(f"Loaded {len(stars)} stars from catalog")
        print(f"Sensor: {sensor.image_size}x{sensor.image_size}, "
              f"FOV={sensor.fov_deg}°, f={sensor.focal_length_mm}mm")

    # Initialize renderer
    sigma = psf_cfg.get('sigma', 0.45)
    from core.psf import GaussianPSF
    renderer = BaseStarImage(psf=GaussianPSF(sigma=sigma))

    # Build noise pipeline
    if enable_noise:
        pipeline = build_pipeline(config, enable_motion_blur)
        if verbose:
            print(f"Pipeline: {[c.get_config()['type'] for c in pipeline._components]}")
    else:
        pipeline = None

    # Output directories
    output_path = Path(output_dir)
    images_dir = output_path / 'images'
    jsons_dir = output_path / 'jsons'
    images_dir.mkdir(parents=True, exist_ok=True)
    jsons_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    for i in range(num_images):
        # Sample camera pose
        roll_range = pose_cfg.get('roll_range', [0.0, 360.0])
        ra, dec, wx, wy, exposure, roll = random_camera_pose(
            pose_cfg['ra_range'], pose_cfg['dec_range'],
            pose_cfg['wx_range'], pose_cfg['wy_range'],
            pose_cfg['exposure_time_range'], roll_range, rng
        )

        # Render base image → ImageWithMeta
        img = renderer.generate_from_catalog(
            stars, sensor,
            ra_0=ra, dec_0=dec, roll_deg=roll,
            catalog_path=str(catalog_path)
        )

        # Apply noise pipeline
        if pipeline is not None:
            img.extra['wx_deg_s'] = wx
            img.extra['wy_deg_s'] = wy
            img.extra['exposure_time_s'] = exposure
            img = pipeline.run(img)

        # Clip and convert to uint8 for saving
        final_image = np.clip(img.image, 0, 255).astype(np.uint8)

        # Save image
        Image.fromarray(final_image).save(images_dir / f'{i:05d}.png')

        # Save metadata JSON
        metadata = {
            'image_id': i,
            'camera_pose': {
                'ra_deg': float(ra),
                'dec_deg': float(dec),
                'roll_deg': float(roll),
                'wx_deg_s': float(wx),
                'wy_deg_s': float(wy),
                'exposure_time_s': float(exposure),
            },
            'sensor': sensor.to_dict(),
            'star_count': int(img.star_count),
            'star_coords': img.star_coords.tolist() if img.star_coords is not None else [],
            'star_vmag': img.star_vmag.tolist() if img.star_vmag is not None else [],
            'catalog_path': img.catalog_path,
        }
        with open(jsons_dir / f'{i:05d}.json', 'w') as f:
            json.dump(metadata, f, indent=2)

        if verbose and (i + 1) % 10 == 0:
            print(f"Generated {i + 1}/{num_images} images")

    # Save global config used
    with open(output_path / 'config_used.yaml', 'w') as f:
        yaml.dump(config, f)

    if verbose:
        print(f"Done! Generated {num_images} images in {output_dir}")
        print(f"  Images: {images_dir}")
        print(f"  JSON metadata: {jsons_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='StarSim CLI - Generate simulated star images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --output-dir ./output --num-images 100
  %(prog)s --output-dir ./output --num-images 50 --seed 42
  %(prog)s --output-dir ./output --num-images 10 --no-noise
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
        help='Path to config YAML (default: StarSim/config/default.yaml)'
    )
    parser.add_argument(
        '--seed', '-s',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--no-noise',
        action='store_true',
        help='Disable noise pipeline (generate clean star images only)'
    )
    parser.add_argument(
        '--no-motion-blur',
        action='store_true',
        help='Disable motion blur despite config'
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
        # Try relative to StarSim package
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
        enable_noise=not args.no_noise,
        enable_motion_blur=not args.no_motion_blur,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
