#coding:gbk
# [file name]: visualize_dataset_gaussian_blur_random.py
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import cv2
from PIL import Image
import argparse

def generate_blur_gaussian_psf(center_x, center_y, amplitude, sigma, length, angle_rad, image_size):
    """
    (保持不变) 生成带运动模糊的星点PSF
    """
    dx = (length / 2.0) * np.cos(angle_rad)
    dy = (length / 2.0) * np.sin(angle_rad)
    
    start_x = center_x - dx
    start_y = center_y - dy
    end_x = center_x + dx
    end_y = center_y + dy
    
    margin = int(np.ceil(length/2 + 3 * sigma))
    x_min = max(0, int(center_x) - margin)
    x_max = min(image_size, int(center_x) + margin + 1)
    y_min = max(0, int(center_y) - margin)
    y_max = min(image_size, int(center_y) + margin + 1)
    
    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0)), (0, 0, 0, 0)
    
    y_grid = (np.arange(y_min, y_max) + 0.5)[:, np.newaxis]
    x_grid = (np.arange(x_min, x_max) + 0.5)[np.newaxis, :]
    
    b_minus_a_x = end_x - start_x
    b_minus_a_y = end_y - start_y
    seg_len_sq = b_minus_a_x**2 + b_minus_a_y**2
    
    if seg_len_sq < 1e-6:
        r_squared = (x_grid - center_x)**2 + (y_grid - center_y)**2
        gaussian = amplitude * np.exp(-r_squared / (2 * sigma**2))
        return gaussian, (x_min, x_max, y_min, y_max)
    
    p_minus_a_x = x_grid - start_x
    p_minus_a_y = y_grid - start_y
    
    t = (p_minus_a_x * b_minus_a_x + p_minus_a_y * b_minus_a_y) / seg_len_sq
    t_clipped = np.clip(t, 0.0, 1.0)
    
    closest_x = start_x + t_clipped * b_minus_a_x
    closest_y = start_y + t_clipped * b_minus_a_y
    
    dist_sq = (x_grid - closest_x)**2 + (y_grid - closest_y)**2
    
    energy_factor = 1.0 / (1.0 + length / (2*sigma)) 
    gaussian = (amplitude * 0.3) * np.exp(-dist_sq / (2 * sigma**2))
    
    return gaussian, (x_min, x_max, y_min, y_max)

def generate_gaussian_psf(center_x, center_y, amplitude, sigma, image_size):
    """(保持不变)"""
    radius = int(np.ceil(3 * sigma))
    x_min = max(0, int(center_x) - radius)
    x_max = min(image_size, int(center_x) + radius + 1)
    y_min = max(0, int(center_y) - radius)
    y_max = min(image_size, int(center_y) + radius + 1)
    
    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0)), (0, 0, 0, 0)
    
    y_coords = (np.arange(y_min, y_max) + 0.5)[:, np.newaxis]
    x_coords = (np.arange(x_min, x_max) + 0.5)[np.newaxis, :]
    
    r_squared = (x_coords - center_x)**2 + (y_coords - center_y)**2
    gaussian = amplitude * np.exp(-r_squared / (2 * sigma**2))
    
    return gaussian, (x_min, x_max, y_min, y_max)

def create_flat_structure_dataset(dataset, output_dir, image_size, original_size, 
                                 max_images, sigma, 
                                 # 物理参数传入
                                 w_min, w_max, exposure_time, focal_length, pixel_size_mm):
    """
    创建数据集，每次循环随机生成运动参数
    """
    print(f"开始生成数据集，角速度范围: [{w_min}, {w_max}] deg/s (随机方向)...")
    
    images_dir = os.path.join(output_dir, 'images')
    jsons_dir = os.path.join(output_dir, 'jsons')
    masks_dir = os.path.join(output_dir, 'masks')
    
    for dir_path in [images_dir, jsons_dir, masks_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    main_star_labels = dataset['main_star_label']
    points = dataset['points']
    
    total_images = min(max_images, len(points)) if max_images > 0 else len(points)
    scale_factor = image_size / original_size
    generated_count = 0
    
    for i in tqdm(range(total_images), desc="生成中"):
        # 生成随机运动参数 
        # 随机正负号
        sign_x = 1 if np.random.random() < 0.5 else -1
        sign_y = 1 if np.random.random() < 0.5 else -1
        
        # 随机角速度大小 (deg/s)
        wx_deg = sign_x * np.random.uniform(w_min, w_max)
        wy_deg = sign_y * np.random.uniform(w_min, w_max)
        
        # 转换为弧度
        wx_rad = np.deg2rad(wx_deg)
        wy_rad = np.deg2rad(wy_deg)
        
        # 计算物理位移 (mm)
        # 像移公式: delta = f * tan(omega * t)
        shift_x_mm = focal_length * np.tan(wy_rad * exposure_time) # Wy 导致 X轴位移
        shift_y_mm = focal_length * np.tan(wx_rad * exposure_time) # Wx 导致 Y轴位移
        
        # 转换为像素 (px)
        shift_x_px = shift_x_mm / pixel_size_mm
        shift_y_px = shift_y_mm / pixel_size_mm
        
        # 合成运动矢量
        motion_length_px = np.sqrt(shift_x_px**2 + shift_y_px**2)
        motion_angle_rad = np.arctan2(shift_y_px, shift_x_px)
        # ===============================================

        point_array = points[i]
        if isinstance(point_array, list): point_array = np.array(point_array)
        elif not isinstance(point_array, np.ndarray): continue
        
        if point_array.shape[1] < 3: continue

        x_coords = point_array[:, 0] * scale_factor
        y_coords = point_array[:, 1] * scale_factor
        gray_values = point_array[:, 2]
            
        star_image = np.zeros((image_size, image_size), dtype=np.float32)
        binary_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        valid_stars_info = []
        
        for j in range(len(x_coords)):
            cx, cy = x_coords[j], y_coords[j]
            amp = gray_values[j]
            
            # 如果运动太小（比如小于0.1像素），就当做静止处理，节省计算
            if motion_length_px > 0.1:
                psf, (x0, x1, y0, y1) = generate_blur_gaussian_psf(
                    cx, cy, amp, sigma, motion_length_px, motion_angle_rad, image_size
                )
            else:
                psf, (x0, x1, y0, y1) = generate_gaussian_psf(
                    cx, cy, amp, sigma, image_size
                )
            
            if psf.size > 0:
                star_image[y0:y1, x0:x1] += psf
                if 0 <= int(cy) < image_size and 0 <= int(cx) < image_size:
                    binary_mask[int(cy), int(cx)] = 255
                    valid_stars_info.append({
                        'star_id': j,
                        'x': int(cx), 'y': int(cy),
                        'gray_value': float(amp),
                        'original_x': float(point_array[j, 0]),
                        'original_y': float(point_array[j, 1]),
                    })

        star_image_uint8 = np.clip(star_image, 0, 255).astype(np.uint8)
        star_image_rgb = np.stack([star_image_uint8]*3, axis=2)
        Image.fromarray(star_image_rgb).save(os.path.join(images_dir, f'{i}.png'))
        Image.fromarray(binary_mask).save(os.path.join(masks_dir, f'{i}.png'))
        
        # 记录JSON：现在包含该图像具体的随机运动参数
        json_data = {
            'image_id': i,
            'motion_params': {
                'wx': float(wx_deg),         # 记录具体的 wx
                'wy': float(wy_deg),         # 记录具体的 wy
                'te': float(exposure_time),
                'blur_length_px': float(motion_length_px),
                'blur_angle': float(np.rad2deg(motion_angle_rad))
            },
            'stars': valid_stars_info
        }
        with open(os.path.join(jsons_dir, f'{i}.json'), 'w') as f:
            json.dump(json_data, f, indent=2)
            
        generated_count += 1

    return generated_count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--original_size", type=int, default=800)
    parser.add_argument("--sigma", type=float, default=0.45, help="静态高斯半径")
    parser.add_argument("--limit", type=int, default=500)
    
    # === 修改参数：使用范围控制 ===
    parser.add_argument("--w_min", type=float, default=0.5, help="最小角速度 (deg/s)")
    parser.add_argument("--w_max", type=float, default=3.0, help="最大角速度 (deg/s)")
    
    parser.add_argument("--te", type=float, default=0.1, help="曝光时间 (s)")
    parser.add_argument("--focal_length", type=float, default=50.0, help="焦距 (mm)")
    parser.add_argument("--fov", type=float, required=True, help="视场角 (degrees)")
    
    args = parser.parse_args()
    
    # 1. 计算基础物理参数
    fov_rad_total = np.deg2rad(args.fov)
    sensor_width_mm = 2 * args.focal_length * np.tan(fov_rad_total / 2.0)
    pixel_size_mm = sensor_width_mm / args.image_size
    
    print("="*60)
    print(f"随机运动模糊数据集生成配置:")
    print(f"  角速度范围: +/- [{args.w_min}, {args.w_max}] °/s")
    print(f"  曝光时间: {args.te} s")
    print(f"  像元尺寸: {pixel_size_mm*1000:.2f} um")
    print("="*60)

    # 2. 设置输出目录
    dataset = np.load(args.dataset_file, allow_pickle=True).item()
    if args.output_dir:
        output_dir = args.output_dir
    else:
        base_dir = os.path.dirname(args.dataset_file)
        # 文件夹名体现范围
        folder_name = f"dataset_blur_random_W{args.w_min}-{args.w_max}"
        output_dir = os.path.join(base_dir, folder_name)

    # 3. 生成数据 (传入范围参数，在内部循环生成)
    create_flat_structure_dataset(
        dataset, output_dir, 
        args.image_size, args.original_size, 
        args.limit, args.sigma,
        w_min=args.w_min,
        w_max=args.w_max,
        exposure_time=args.te,
        focal_length=args.focal_length,
        pixel_size_mm=pixel_size_mm
    )