#coding:gbk
# [file name]: visualize_dataset_gaussian.py
# 使用2D高斯分布模拟星点PSF扩散
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import cv2
from PIL import Image
from skimage import util as skimage_util 


def generate_gaussian_psf(center_x, center_y, amplitude, sigma, image_size):
    # 确定影响范围(3sigma约覆盖99.7%能量)
    radius = int(np.ceil(3 * sigma))
    x_min = max(0, int(center_x) - radius)
    x_max = min(image_size, int(center_x) + radius + 1)
    y_min = max(0, int(center_y) - radius)
    y_max = min(image_size, int(center_y) + radius + 1)
    
    # 如果超出边界，返回空数组
    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0)), (0, 0, 0, 0)
    
    # 使用像素中心坐标
    y_coords = (np.arange(y_min, y_max) + 0.5)[:, np.newaxis]  # 列向量 (height, 1)
    x_coords = (np.arange(x_min, x_max) + 0.5)[np.newaxis, :]  # 行向量 (1, width)
    
    # 计算距离平方
    r_squared = (x_coords - center_x)**2 + (y_coords - center_y)**2
    
    # 新公式：g(x,y) = A * exp(-r?/(2σ?))
    # 这样中心(r=0)的值就是A
    gaussian = amplitude * np.exp(-r_squared / (2 * sigma**2))
    
    return gaussian, (x_min, x_max, y_min, y_max)



from skimage import util as skimage_util

def add_gaussian_noise(image, mean=0.0, sigma=0.1):
    """
    使用 skimage.util.random_noise 添加高斯噪声
    :param image: 输入图像 (uint8 或 float32，单通道)
    :param mean:  高斯噪声均值 (默认0.0)
    :param sigma: 高斯噪声标准差 (默认0.1)，内部转换为 var=sigma?
    :return: 添加高斯噪声后的图像 (uint8)
    """
    print(f"添加高斯噪声: mean={mean}, sigma={sigma}, var={sigma**2:.6f}")
    # skimage.random_noise 要求输入为 float，值域 [0,1]
    image_float = image.astype(np.float32) / 255.0
    # mode='gaussian'，var=sigma?
    noisy_float = skimage_util.random_noise(image_float, mode='gaussian',
                                            mean=mean, var=sigma**2)
    # 输出已被 skimage 裁剪到 [0,1]，转回 uint8
    noisy_image = (noisy_float * 255).astype(np.uint8)
    return noisy_image



def add_salt_pepper_noise(image, density=0.01):
    """
    使用 skimage.util.random_noise 添加椒盐噪声
    :param image:   输入图像 (uint8，单通道)
    :param density: 椒盐噪声密度，受污染像素占总像素比例 (默认0.01，与文献一致)
    :return: 添加椒盐噪声后的图像 (uint8)
    """
    print(f"添加椒盐噪声: density={density}")
    # skimage.random_noise 要求输入为 float，值域 [0,1]
    image_float = image.astype(np.float32) / 255.0
    # mode='s&p'，amount=density，salt_vs_pepper=0.5（盐椒各半）
    noisy_float = skimage_util.random_noise(image_float, mode='s&p',
                                            amount=density,salt_vs_pepper=0.0)
    # 输出已被 skimage 裁剪到 [0,1]，转回 uint8
    noisy_image = (noisy_float * 255).astype(np.uint8)
    return noisy_image



def add_stray_light_noise(image, max_intensity=88, center=None, sigma_ratio=0.3):
    """
    添加不均匀背景杂散光噪声（模拟月亮/地球/太阳杂散光）
    :param image: 输入图像 (uint8, 单通道)
    :param max_intensity: 杂散光最大亮度值 (默认88，与文献一致)
    :param center: 杂散光中心位置 (y, x)，默认随机选取图像角落附近
    :param sigma_ratio: 高斯光晕扩散范围占图像尺寸的比例 (默认0.3)
    :return: 叠加杂散光后的图像 (uint8)
    """
    h, w = image.shape

    # 默认随机选取图像边缘附近作为杂散光来源中心
    # 模拟光源在视场外但影响到图像边缘的效果
    if center is None:
        edge_options = [
            (0, np.random.randint(0, w)),           # 上边缘
            (h - 1, np.random.randint(0, w)),        # 下边缘
            (np.random.randint(0, h), 0),            # 左边缘
            (np.random.randint(0, h), w - 1),        # 右边缘
        ]
        center = edge_options[np.random.randint(0, 4)]

    cy, cx = center
    sigma = min(h, w) * sigma_ratio

    print(f"添加杂散光噪声: max_intensity={max_intensity}, center=({cy},{cx}), sigma={sigma:.1f}")

    # 生成二维高斯杂散光背景
    y_coords, x_coords = np.mgrid[0:h, 0:w]
    stray_light = max_intensity * np.exp(
        -((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2)
    )

    # 叠加到图像（浮点运算后裁剪回 uint8）
    noisy = np.clip(image.astype(np.float32) + stray_light, 0, 255).astype(np.uint8)
    return noisy



def add_all_noise(image,
                  add_gaussian=False, noise_mean=0.0, noise_sigma=0.1,
                  add_sp=False, sp_density=0.01,
                  add_stray=False, stray_intensity=88,
                  stray_center=None, stray_sigma_ratio=0.3):
    """
    统一噪声叠加函数：高斯噪声 + 椒盐噪声 + 杂散光噪声
    """
    # 统一转为 uint8 作为基础
    noisy = np.clip(image, 0, 255).astype(np.uint8)

    # 步骤1：先叠加杂散光（背景级干扰，最先加）
    if add_stray:
        noisy = add_stray_light_noise(noisy,
                                      max_intensity=stray_intensity,
                                      center=stray_center,
                                      sigma_ratio=stray_sigma_ratio)

    # 步骤2：叠加高斯噪声（传感器热噪声/读出噪声）
    if add_gaussian:
        noisy = add_gaussian_noise(noisy, mean=noise_mean, sigma=noise_sigma)

    # 步骤3：叠加椒盐噪声（最后加，模拟像素坏点/切换噪声）
    if add_sp:
        noisy = add_salt_pepper_noise(noisy, sp_density)

    return noisy


def remove_duplicate_coordinates(points, threshold=1.0):
    """
    移除重复的坐标点
    :param points: 点数组 [x, y, gray]
    :param threshold: 重复判定阈值
    :return: 去重后的点数组
    """
    if len(points) == 0:
        return points
    
    unique_points = []
    used_coords = set()
    
    for point in points:
        x, y, gray = point[0], point[1], point[2]
        coord_key = (int(x), int(y))  # 使用整数坐标作为键
        
        if coord_key not in used_coords:
            unique_points.append(point)
            used_coords.add(coord_key)
        else:
            # 如果是重复点，跳过
            continue
    
    print(f"移除 {len(points) - len(unique_points)} 个重复坐标点")
    return np.array(unique_points)


def create_flat_structure_dataset(dataset, output_dir, image_size=256, original_size=800,
                                  max_images=500, sigma=0.45,
                                  add_noise=False, noise_mean=0.0, noise_sigma=0.1,
                                  add_sp=False, sp_density=0.01,
                                  add_stray=False, stray_intensity=88,
                                  stray_sigma_ratio=0.3):
    """
    创建扁平结构的数据集 - 使用2D高斯PSF模型
    :param sigma: 高斯PSF扩散半径(像元单位)，默认0.45
    """
    print("创建扁平结构数据集(2D高斯PSF模型)...")
    
    # 计算缩放因子
    scale_factor = image_size / original_size
    
    # 创建输出目录
    images_dir = os.path.join(output_dir, 'images')
    jsons_dir = os.path.join(output_dir, 'jsons')
    masks_dir = os.path.join(output_dir, 'masks')
    
    for dir_path in [images_dir, jsons_dir, masks_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    main_star_labels = dataset['main_star_label']
    points = dataset['points']
    
    # 限制生成数量
    if max_images > 0:
        total_images = min(max_images, len(points))
    else:
        total_images = len(points)
    
    print(f"生成 {total_images} 张图像...")
    
    generated_count = 0
    for i in tqdm(range(total_images), desc="生成数据集"):
        main_star_label = main_star_labels[i]
        point_array = points[i]
        
        # 确保point_array是numpy数组
        if isinstance(point_array, list):
            point_array = np.array(point_array)
        elif not isinstance(point_array, np.ndarray):
            continue
        
        # 移除重复坐标
        point_array = remove_duplicate_coordinates(point_array)
        
        # 生成图像、掩码和JSON
        generated_count += generate_single_sample_gaussian(
            i, point_array, main_star_label,
            images_dir, jsons_dir, masks_dir,
            image_size, original_size, sigma,
            add_noise, noise_mean, noise_sigma,
            add_sp, sp_density,
            add_stray, stray_intensity, stray_sigma_ratio
        )
    
    print(f"数据集生成完成！共生成 {generated_count} 个样本")
    print(f"图像: {images_dir} ({len(os.listdir(images_dir))} 文件)")
    print(f"JSON: {jsons_dir} ({len(os.listdir(jsons_dir))} 文件)")
    print(f"掩码: {masks_dir} ({len(os.listdir(masks_dir))} 文件)")
    
    return generated_count


def generate_single_sample_gaussian(id, points, main_star_label, images_dir, jsons_dir, masks_dir,
                                    image_size=256, original_size=800, sigma=0.45,
                                    add_noise=False, noise_mean=0.0, noise_sigma=0.1,
                                    add_sp=False, sp_density=0.01,
                                    add_stray=False, stray_intensity=88,
                                    stray_sigma_ratio=0.3):
    """
    生成单个样本的所有文件 - 使用2D高斯PSF模型
    """
    try:
        # 计算缩放因子
        scale_factor = image_size / original_size
        
        # 提取坐标和灰度值
        if points.shape[1] == 3:
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            gray_values = points[:, 2]
        else:
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            gray_values = np.ones(len(points)) * 128
        
        # 坐标缩放
        x_coords_scaled = x_coords * scale_factor
        y_coords_scaled = y_coords * scale_factor
        
        # 将星点中心对齐到最近的像素中心
        # 这样可以保证高斯分布的对称性
        # 像素[n]的中心坐标是 n+0.5
        x_coords_centered = np.round(x_coords_scaled) + 0.5
        y_coords_centered = np.round(y_coords_scaled) + 0.5
        
        # ===== 使用2D高斯PSF生成图像 =====
        star_image = np.zeros((image_size, image_size), dtype=np.float32)
        
        # 叠加每个星点的高斯分布 - 每个星点独立归一化
        for i in range(len(x_coords_scaled)):
            # 使用对齐后的像素中心坐标
            # 像素[n]的中心坐标是 n+0.5，先取整再加0.5
            x_center_pixel = int(np.floor(x_coords_scaled[i]))  # 像素索引
            y_center_pixel = int(np.floor(y_coords_scaled[i]))  # 像素索引
            x_center = x_center_pixel + 0.5  # 像素中心坐标
            y_center = y_center_pixel + 0.5  # 像素中心坐标
            amplitude = gray_values[i]  # 使用原始灰度值作为能量幅度A
            
            gaussian_psf, (x_min, x_max, y_min, y_max) = \
                generate_gaussian_psf(x_center, y_center, amplitude, sigma, image_size)
            
            # 每个PSF独立归一化到其灰度值
            if gaussian_psf.size > 0:
                psf_max = gaussian_psf.max()
                if psf_max > 0:
                    # 叠加到图像
                    star_image[y_min:y_max, x_min:x_max] += gaussian_psf

       
        if add_noise or add_sp or add_stray:
            star_image_uint8 = add_all_noise(
                star_image,
                add_gaussian=add_noise,   noise_mean=noise_mean, noise_sigma=noise_sigma,
                add_sp=add_sp,            sp_density=sp_density,
                add_stray=add_stray,      stray_intensity=stray_intensity,
                stray_sigma_ratio=stray_sigma_ratio
            )
        else:
            star_image_uint8 = np.clip(star_image, 0, 255).astype(np.uint8)

        # 创建三通道RGB图像（灰度图的三通道值相同）
        #star_image_rgb = np.stack([star_image_uint8, star_image_uint8, star_image_uint8], axis=2)
        
        
        # 保存图像（背景黑色，星点亮）
        image_path = os.path.join(images_dir, f'{id}.png')
        Image.fromarray(star_image_uint8).save(image_path)
        
        # ===== 生成掩码和JSON =====
        # 生成二值掩码（使用原始方法：标记星点中心位置）
        binary_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # 使用浮点数坐标
        position_data = {
            'image_id': int(id),
            'main_star_label': str(main_star_label),
            'image_size': image_size,
            'original_size': original_size,
            'scale_factor': float(scale_factor),
            'num_stars': len(x_coords_scaled),
            'stars': []
        }
        
        valid_stars = 0
        used_positions = set()
        
        for i, (x, y, gray) in enumerate(zip(x_coords_scaled, y_coords_scaled, gray_values)):
            x_clipped = np.clip(x, 0, image_size - 1)
            y_clipped = np.clip(y, 0, image_size - 1)
            
            position_key = (int(x_clipped), int(y_clipped))  # 作为键时使用整数
            
            if position_key not in used_positions:
                binary_mask[int(y_clipped), int(x_clipped)] = 255  # 掩码索引需要整数
                
                position_data['stars'].append({
                    'star_id': i,
                    #'x': round(float(x_clipped), 4),
                    #'y': round(float(y_clipped), 4),
                    'x': int(x_clipped),
                    'y': int(y_clipped),
                    'gray_value': float(gray),
                    'x_original': float(points[i, 0]),
                    'y_original': float(points[i, 1]),
                    #'x_scaled': float(x_coords_scaled[i]),
                    #'y_scaled': float(y_coords_scaled[i]),
                    #'x_centered': float(x_coords_centered[i]),
                    #'y_centered': float(y_coords_centered[i])
                })
                valid_stars += 1
                used_positions.add(position_key)
        
        position_data['num_valid_stars'] = valid_stars
        
        # 保存文件
        mask_path = os.path.join(masks_dir, f'{id}.png')
        json_path = os.path.join(jsons_dir, f'{id}.json')
        
        # 保存掩码
        Image.fromarray(binary_mask).save(mask_path)
        
        # 保存JSON
        with open(json_path, 'w') as f:
            json.dump(position_data, f, indent=2, ensure_ascii=False)
        
        if id < 3:  # 只打印前3个样本的信息
            print(f"样本 {id}: 成功生成 {valid_stars} 个有效星点, "
                  f"图像峰值={star_image.max():.2f}, "
                  f"掩码非零点={np.count_nonzero(binary_mask)}")
        
        return 1
    
    except Exception as e:
        print(f"生成样本 {id} 时出错: {e}")
        import traceback
        traceback.print_exc()
        return 0

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Generate 256x256 images from points dataset using 2D Gaussian PSF model.")
    parser.add_argument("--dataset_file", type=str, required=True,
                        help="Path to the dataset file containing points and labels.")
    parser.add_argument("--output_dir", type=str, required=False,
                        help="Directory to save the output images.")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Size of the output images in pixels.")
    parser.add_argument("--original_size", type=int, default=800,
                        help="Original size of coordinates in the dataset.")
    parser.add_argument("--sigma", type=float, default=0.45,
                        help="Gaussian PSF sigma parameter (in pixels).")
    parser.add_argument("--limit", type=int, default=500,
                        help="Limit the number of images (e.g., 500 for first 500 images).")


    parser.add_argument("--add_noise", action='store_true',
                        help="Add Gaussian noise to images.")
    parser.add_argument("--noise_mean", type=float, default=0.0,
                        help="Mean of Gaussian noise (default: 0.0).")
    parser.add_argument("--noise_sigma", type=float, default=0.0,
                        help="Standard deviation of Gaussian noise (default: 0.0).")
    parser.add_argument("--add_sp", action='store_true',
                        help="Add salt-and-pepper noise to images.")
    parser.add_argument("--sp_density", type=float, default=0.01,
                        help="Density of salt-and-pepper noise, ratio of affected pixels (default: 0.01).")
    parser.add_argument("--add_stray", action='store_true',
                        help="Add stray light (uneven background) noise to images.")
    parser.add_argument("--stray_intensity", type=float, default=88,
                        help="Maximum intensity of stray light noise (default: 88, consistent with paper).")
    parser.add_argument("--stray_sigma_ratio", type=float, default=0.3,
                        help="Gaussian spread ratio of stray light relative to image size (default: 0.3).")

    args = parser.parse_args()
    
    # 加载数据集
    dataset = np.load(args.dataset_file, allow_pickle=True).item()
    
    # 设置输出目录
    if args.output_dir:
        output_dir = args.output_dir
    else:
        base_dir = os.path.dirname(args.dataset_file)
        dataset_name = os.path.splitext(os.path.basename(args.dataset_file))[0]
        output_dir = os.path.join(base_dir, f"{dataset_name}_gaussian_output")
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 从数据集中提取 points 和 main_star_labels
    main_star_labels = dataset['main_star_label']
    points = dataset['points']
    
    image_size = args.image_size
    original_size = args.original_size
    sigma = args.sigma
    noise_sigma= args.noise_sigma
    
    # 计算实际生成的样本数
    if args.limit > 0:
        total_images = min(args.limit, len(points))
    else:
        total_images = len(points)
    
    # 打印配置信息
    print(f"=== 配置信息 ===")
    print(f"目标图像尺寸: {image_size}×{image_size} 像元")
    print(f"原始坐标尺寸: {original_size}×{original_size}")
    print(f"缩放因子: {image_size/original_size:.3f}")
    print(f"静态PSF模型: 2D高斯分布")
    print(f"静态PSF参数: σ={sigma} 像元")
    print(f"高斯噪声: {'开启' if args.add_noise else '关闭'}, mean={args.noise_mean}, σ={noise_sigma}")
    print(f"椒盐噪声: {'开启' if args.add_sp else '关闭'}, density={args.sp_density}")
    print(f"杂散光噪声: {'开启' if args.add_stray else '关闭'}, "
          f"max_intensity={args.stray_intensity}, sigma_ratio={args.stray_sigma_ratio}")
    print(f"像元大小: 16μm×16μm (论文设定)")
    print(f"输出目录: {output_dir}")
    print(f"总样本数: {len(points)}")
    print(f"计划生成: {total_images}")
    if points and len(points) > 0:
        print(f"Points feature dimension: {points[0].shape[1]}")
    
    # 分析数据集中灰度值的分布
    all_gray_values = []
    all_original_coords = []
    for i, point_array in enumerate(points[:total_images]):
        if isinstance(point_array, list):
            point_array = np.array(point_array)
        
        if len(point_array) == 0:
            continue
            
        if point_array.shape[1] == 3:
            gray_vals = point_array[:, 2]
            x_coords = point_array[:, 0]
            y_coords = point_array[:, 1]
        else:
            if point_array.shape[1] > 2:
                gray_vals = point_array[:, 2]
                x_coords = point_array[:, 0]
                y_coords = point_array[:, 1]
            else:
                gray_vals = np.ones(len(point_array)) * 128
                x_coords = point_array[:, 0]
                y_coords = point_array[:, 1]
        
        all_gray_values.extend(gray_vals)
        all_original_coords.extend(zip(x_coords, y_coords))
    
    if all_gray_values:
        all_gray_values = np.array(all_gray_values)
        all_original_coords = np.array(all_original_coords)
    
    print(f"\n=== 数据统计 ===")
    if len(all_gray_values) > 0:
        print(f"灰度值统计:")
        print(f"  最小值: {all_gray_values.min():.2f}")
        print(f"  最大值: {all_gray_values.max():.2f}")
        print(f"  平均值: {all_gray_values.mean():.2f}")
        print(f"  标准差: {all_gray_values.std():.2f}")
        print(f"原始坐标范围:")
        print(f"  X: [{all_original_coords[:, 0].min():.1f}, {all_original_coords[:, 0].max():.1f}]")
        print(f"  Y: [{all_original_coords[:, 1].min():.1f}, {all_original_coords[:, 1].max():.1f}]")
    else:
        print("警告: 没有有效的灰度值数据")
    
    
    # 生成扁平结构数据集
    print(f"\n开始生成高斯PSF数据集...")
    generated_count = create_flat_structure_dataset(
        dataset, output_dir, image_size, original_size, args.limit, sigma,
        args.add_noise, args.noise_mean, args.noise_sigma,
        args.add_sp, args.sp_density,
        args.add_stray, args.stray_intensity, args.stray_sigma_ratio
    )

    # 保存统计信息
    with open(os.path.join(output_dir, 'statistic.json'), 'w') as f:
        data = {
            "image_config": {
                "target_size": image_size,
                "original_size": original_size,
                "scale_factor": float(image_size / original_size),
                "structure": "flat",
                "pixel_size_um": 16,
                "rendering_model": "2D_Gaussian_PSF",
                "noise_gaussian": {
                    "enabled": args.add_noise,
                    "mean": args.noise_mean if args.add_noise else 0.0,
                    "sigma": args.noise_sigma if args.add_noise else 0.0
                },
                "noise_salt_pepper": {
                    "enabled": args.add_sp,
                    "density": args.sp_density if args.add_sp else 0.0
                },
                "noise_stray_light": {
                    "enabled": args.add_stray,
                    "max_intensity": args.stray_intensity if args.add_stray else 0.0,
                    "sigma_ratio": args.stray_sigma_ratio if args.add_stray else 0.0
                }
            },
            "psf_model": {
                "type": "2D_Gaussian",
                "sigma_pixels": float(sigma),
                "dispersion_area": "3x3_pixels",
                "formula": "g(x,y) = A/(2πσ?) * exp(-[(x-x0)?+(y-y0)?]/(2σ?))",
                "energy_concentration": "90% within 3x3 pixels when σ=0.45"
            },
            "total_samples": len(points),
            "generated_samples": generated_count,
            "gray_value_statistics": {
                "min": float(np.min(all_gray_values)) if len(all_gray_values) > 0 else 0.0,
                "max": float(np.max(all_gray_values)) if len(all_gray_values) > 0 else 0.0,
                "mean": float(np.mean(all_gray_values)) if len(all_gray_values) > 0 else 0.0,
                "std": float(np.std(all_gray_values)) if len(all_gray_values) > 0 else 0.0,
                "median": float(np.median(all_gray_values)) if len(all_gray_values) > 0 else 0.0
            },
            "coordinate_statistics": {
                "original_x_range": [
                    float(all_original_coords[:, 0].min()) if len(all_original_coords) > 0 else 0.0,
                    float(all_original_coords[:, 0].max()) if len(all_original_coords) > 0 else 0.0
                ],
                "original_y_range": [
                    float(all_original_coords[:, 1].min()) if len(all_original_coords) > 0 else 0.0,
                    float(all_original_coords[:, 1].max()) if len(all_original_coords) > 0 else 0.0
                ],
                "scaled_range": [0, image_size-1]
            }
        }
        json.dump(data, f, indent=4, ensure_ascii=False)
        print("\n统计信息已保存到 statistic.json")
    
    print(f"\n处理完成!")
    print(f"输出目录: {output_dir}")