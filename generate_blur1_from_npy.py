import argparse
import json
import os

import numpy as np

from draw_blur_noise_fix import create_flat_structure_dataset


def collect_statistics(dataset, total_images):
    points = dataset["points"]
    all_gray_values = []
    all_original_coords = []
    all_motion_lxy = []
    all_motion_sin_a = []
    all_motion_cos_a = []

    for point_array in points[:total_images]:
        if isinstance(point_array, list):
            point_array = np.array(point_array)
        if not isinstance(point_array, np.ndarray) or len(point_array) == 0:
            continue
        if point_array.shape[1] >= 6:
            all_gray_values.extend(point_array[:, 2])
            all_original_coords.extend(zip(point_array[:, 0], point_array[:, 1]))
            all_motion_lxy.extend(point_array[:, 3])
            all_motion_sin_a.extend(point_array[:, 4])
            all_motion_cos_a.extend(point_array[:, 5])
        else:
            all_gray_values.extend(np.ones(len(point_array)) * 128)
            all_original_coords.extend(zip(point_array[:, 0], point_array[:, 1]))

    return {
        "gray": np.asarray(all_gray_values, dtype=np.float32),
        "coords": np.asarray(all_original_coords, dtype=np.float32),
        "lxy": np.asarray(all_motion_lxy, dtype=np.float32),
        "sin_a": np.asarray(all_motion_sin_a, dtype=np.float32),
        "cos_a": np.asarray(all_motion_cos_a, dtype=np.float32),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate blur1.0 image/json dataset from npy point dataset.")
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--original-size", type=int, default=800)
    parser.add_argument("--sigma", type=float, default=0.45)
    parser.add_argument("--blur-sigma", type=float, default=1.0)
    parser.add_argument("--noise-sigma", type=float, default=0.1)
    parser.add_argument("--add-stray", action="store_true", default=False)
    parser.add_argument("--stray-intensity-range", type=float, nargs=2, default=[30.0, 80.0])
    parser.add_argument("--stray-sigma-ratio", type=float, default=0.4)
    parser.add_argument("--stray-p", type=float, default=0.9)
    args = parser.parse_args()
    args.stray_intensity_range = sorted(args.stray_intensity_range)
    args.stray_p = min(max(args.stray_p, 0.0), 1.0)

    dataset = np.load(args.dataset_file, allow_pickle=True).item()
    points = dataset["points"]
    total_images = min(args.limit, len(points)) if args.limit > 0 else len(points)
    os.makedirs(args.output_dir, exist_ok=True)

    generated = create_flat_structure_dataset(
        dataset=dataset,
        output_dir=args.output_dir,
        image_size=args.image_size,
        original_size=args.original_size,
        max_images=args.limit,
        sigma=args.sigma,
        add_blur=True,
        blur_sigma=args.blur_sigma,
        add_noise=True,
        noise_sigma=args.noise_sigma,
        add_stray=args.add_stray,
        stray_intensity_range=args.stray_intensity_range,
        stray_sigma_ratio=args.stray_sigma_ratio,
        stray_p=args.stray_p,
    )

    stats = collect_statistics(dataset, total_images)
    gray = stats["gray"]
    coords = stats["coords"]
    lxy = stats["lxy"]
    nonzero = lxy > 0.001 if lxy.size else np.array([], dtype=bool)

    statistic = {
        "image_config": {
            "target_size": args.image_size,
            "original_size": args.original_size,
            "scale_factor": float(args.image_size / args.original_size),
            "structure": "flat",
            "rendering_model": "2D_Gaussian_PSF_with_motion_blur",
            "noise_added": True,
            "noise_sigma": args.noise_sigma,
            "noise_stray_light": {
                "enabled": args.add_stray,
                "max_intensity_range": args.stray_intensity_range if args.add_stray else [0.0, 0.0],
                "sigma_ratio": args.stray_sigma_ratio if args.add_stray else 0.0,
                "p": args.stray_p if args.add_stray else 0.0,
            },
        },
        "psf_model": {
            "type": "2D_Gaussian",
            "sigma_pixels": args.sigma,
        },
        "motion_blur_config": {
            "enabled": True,
            "blur_sigma": args.blur_sigma,
        },
        "total_samples": len(points),
        "generated_samples": generated,
        "gray_value_statistics": {
            "min": float(gray.min()) if gray.size else 0.0,
            "max": float(gray.max()) if gray.size else 0.0,
            "mean": float(gray.mean()) if gray.size else 0.0,
            "std": float(gray.std()) if gray.size else 0.0,
            "median": float(np.median(gray)) if gray.size else 0.0,
        },
        "motion_blur_statistics": {
            "total_points": int(lxy.size),
            "points_with_motion": int(nonzero.sum()) if lxy.size else 0,
            "motion_blur_ratio": float(nonzero.sum() / lxy.size) if lxy.size else 0.0,
            "L_xy": {
                "min": float(lxy[nonzero].min()) if nonzero.any() else 0.0,
                "max": float(lxy[nonzero].max()) if nonzero.any() else 0.0,
                "mean": float(lxy[nonzero].mean()) if nonzero.any() else 0.0,
            },
        },
        "coordinate_statistics": {
            "original_x_range": [float(coords[:, 0].min()), float(coords[:, 0].max())] if coords.size else [0.0, 0.0],
            "original_y_range": [float(coords[:, 1].min()), float(coords[:, 1].max())] if coords.size else [0.0, 0.0],
            "scaled_range": [0, args.image_size - 1],
        },
    }
    with open(os.path.join(args.output_dir, "statistic.json"), "w", encoding="utf-8") as f:
        json.dump(statistic, f, indent=2, ensure_ascii=False)

    print(f"Generated {generated} samples in {args.output_dir}")


if __name__ == "__main__":
    main()
