#coding:gbk
# [file name]: visualize_dataset_gaussian.py
# 使用2D高斯分布模拟星点PSF扩散
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
from PIL import Image

def generate_blur_gaussian_psf(center_x, center_y, amplitude, blur_sigma, Lxy, sina, cosa, image_size):
    """
    生成带运动模糊的星点PSF:沿着线段方向均匀分布,垂直方向高斯扩散,端点处向外高斯衰减
    :param blur_sigma: 控制垂直于运动轨迹的高斯扩散程度
    """
    # 确保方向向量的长度是1
    direction_len = np.sqrt(sina**2 + cosa**2)
    if direction_len > 0:
        sina = sina / direction_len
        cosa = cosa / direction_len
    
    # 计算线段端点（中心在center_x, center_y）
    half_length = Lxy / 2.0
    start_x = center_x - half_length * cosa
    start_y = center_y - half_length * sina
    end_x = center_x + half_length * cosa
    end_y = center_y + half_length * sina
    
    # 在原来的半径基础上，再增加端点向外扩散的范围
    radius = int(np.ceil(3 * blur_sigma)) + int(np.ceil(blur_sigma*0.5))  # 增加端点扩散范围
    
    x_min = max(0, int(np.floor(min(start_x, end_x))) - radius)
    x_max = min(image_size, int(np.ceil(max(start_x, end_x))) + radius + 1)
    y_min = max(0, int(np.floor(min(start_y, end_y))) - radius)
    y_max = min(image_size, int(np.ceil(max(start_y, end_y))) + radius + 1)
    
    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0)), (0, 0, 0, 0)
    
    # 创建坐标网格
    y_grid = (np.arange(y_min, y_max) + 0.5)[:, np.newaxis]
    x_grid = (np.arange(x_min, x_max) + 0.5)[np.newaxis, :]
    
    # 线段参数化
    dx = end_x - start_x
    dy = end_y - start_y
    length_sq = dx*dx + dy*dy
    
    if length_sq < 1e-6:  # 线段长度几乎为0，退化为单点高斯
        r_squared = (x_grid - center_x)**2 + (y_grid - center_y)**2
        gaussian = amplitude * np.exp(-r_squared / (2 * blur_sigma**2))
        return gaussian, (x_min, x_max, y_min, y_max)
    
    # 计算到线段的最近距离（垂直距离）
    vx = x_grid - start_x
    vy = y_grid - start_y
    
    # 投影参数 t (沿着线段方向的位置)
    t = (vx*dx + vy*dy) / length_sq
    
    # 投影点坐标
    proj_x = start_x + t * dx
    proj_y = start_y + t * dy
    
    # 垂直于线段的距离平方
    perp_dist_sq = (x_grid - proj_x)**2 + (y_grid - proj_y)**2
    
    # 沿着方向的衰减权重：在线段内部为1，在线段外部逐渐衰减
    along_weight = np.ones_like(t)
    
    # 计算到线段端点的距离
    # 到起点的距离
    dist_to_start = np.sqrt((x_grid - start_x)**2 + (y_grid - start_y)**2)
    # 到终点的距离
    dist_to_end = np.sqrt((x_grid - end_x)**2 + (y_grid - end_y)**2)
    # 到线段的最短端点距离
    min_end_dist = np.minimum(dist_to_start, dist_to_end)
    
    # 对于在线段上的点（0 <= t <= 1）：权重为1（保持原亮度）
    # 对于不在线段上的点：根据到最近端点的距离进行高斯衰减
    segment_mask = (t >= 0) & (t <= 1)
    
    # 不在线段上的点进行端点衰减
    endpoint_mask = ~segment_mask
    
    if np.any(endpoint_mask):
        # 端点衰减：使用blur_sigma控制衰减速度
        # 距离小于blur_sigma*3的点有贡献，超过的基本为0
        endpoint_weight = np.exp(-min_end_dist[endpoint_mask]**2 / (2 * blur_sigma**2))
        along_weight[endpoint_mask] = endpoint_weight
    
    # 垂直方向的高斯扩散
    perp_gaussian = np.exp(-perp_dist_sq / (2 * blur_sigma**2))
    
    # 综合高斯分布 = 垂直扩散 × 沿着方向的权重
    gaussian = (amplitude*0.5) * perp_gaussian * along_weight
    
    return gaussian, (x_min, x_max, y_min, y_max)

'''
def generate_blur_gaussian_psf(center_x, center_y, amplitude, blur_sigma, Lxy, sina, cosa, image_size):
    """
    生成带运动模糊的星点PSF：沿着线段方向均匀分布，垂直方向高斯扩散
    :param blur_sigma: 控制垂直于运动轨迹的高斯扩散程度
    """
    # 确保方向向量的长度是1
    direction_len = np.sqrt(sina**2 + cosa**2)
    if direction_len > 0:
        sina = sina / direction_len
        cosa = cosa / direction_len
    
    # 计算线段端点（中心在center_x, center_y）
    half_length = Lxy / 2.0
    start_x = center_x - half_length * cosa
    start_y = center_y - half_length * sina
    end_x = center_x + half_length * cosa
    end_y = center_y + half_length * sina
    
    # 计算影响范围：考虑高斯扩散
    radius = int(np.ceil(3 * blur_sigma))  # 垂直方向的扩散半径
    x_min = max(0, int(np.floor(min(start_x, end_x))) - radius)
    x_max = min(image_size, int(np.ceil(max(start_x, end_x))) + radius + 1)
    y_min = max(0, int(np.floor(min(start_y, end_y))) - radius)
    y_max = min(image_size, int(np.ceil(max(start_y, end_y))) + radius + 1)
    
    if x_min >= x_max or y_min >= y_max:
        return np.zeros((0, 0)), (0, 0, 0, 0)
    
    # 创建坐标网格
    y_grid = (np.arange(y_min, y_max) + 0.5)[:, np.newaxis]
    x_grid = (np.arange(x_min, x_max) + 0.5)[np.newaxis, :]
    
    # 线段参数化
    dx = end_x - start_x
    dy = end_y - start_y
    length_sq = dx*dx + dy*dy
    
    if length_sq < 1e-6:  # 线段长度几乎为0，退化为单点高斯
        r_squared = (x_grid - center_x)**2 + (y_grid - center_y)**2
        gaussian = amplitude * np.exp(-r_squared / (2 * blur_sigma**2))
        return gaussian, (x_min, x_max, y_min, y_max)
    
    # 计算到线段的最近距离（垂直距离）
    vx = x_grid - start_x
    vy = y_grid - start_y
    
    # 投影参数 t (沿着线段方向的位置)
    t = (vx*dx + vy*dy) / length_sq
    
    # 只考虑在线段上的点（0 <= t <= 1）
    # 对于不在线段上的点，距离设为无穷大（实际上会被高斯函数过滤掉）
    mask = (t >= 0) & (t <= 1)
    
    # 投影点坐标
    proj_x = start_x + t * dx
    proj_y = start_y + t * dy
    
    # 垂直于线段的距离平方
    perp_dist_sq = (x_grid - proj_x)**2 + (y_grid - proj_y)**2
    
    # 计算高斯分布：
    # 1. 只有在线段上的点才考虑（沿着方向均匀分布）
    # 2. 垂直方向高斯扩散
    gaussian = np.zeros_like(perp_dist_sq)
    
    # 在线段上的点应用高斯扩散
    gaussian[mask] = amplitude * np.exp(-perp_dist_sq[mask] / (2 * blur_sigma**2))
    
    # 总能量归一化：保持总能量为amplitude * Lxy（线段长度）
    # 实际上，均匀线段上每点的能量应该是amplitude/Lxy，但这里简化处理
    # 因为后面叠加时会做归一化
    
    return gaussian, (x_min, x_max, y_min, y_max)
'''

def generate_gaussian_psf(center_x, center_y, amplitude, sigma, image_size):
    """
    生成单个星点的2D高斯PSF，中心像素值等于amplitude
    :param center_x, center_y: 星点中心坐标(像元坐标)
    :param amplitude: 中心像素的亮度值 A (对应灰度值)
    :param sigma: 高斯扩散半径(像元单位)
    :param image_size: 图像大小
    :return: 2D高斯分布数组和作用区域
    """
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

def add_gaussian_noise(image, sigma):
    """
    为图像添加高斯白噪声
    
    参数:
    image: 输入图像（灰度或彩色）
    sigma: 高斯噪声的标准差
    
    返回:
    添加噪声后的图像
    """
    print(f"进入噪声函数：noise_sigma={sigma}")
    #图像转换为浮点数类型
    image_float = image.astype(np.float32) / 255
    #生成高斯白噪声
    noise = np.random.randn(*image.shape) * sigma + 0.12
    #添加噪声
    noisy_image_float = image_float + noise

    noisy_image_float = np.clip(noisy_image_float, 0, 1)
    #将值限定在[0,1]之间
    noisy_image = (noisy_image_float * 255).astype(np.uint8)

    return noisy_image


def add_stray_light_noise(image, max_intensity=88, center=None, sigma_ratio=0.3):
    h, w = image.shape[:2]

    if center is None:
        edge_options = [
            (0, np.random.randint(0, w)),
            (h - 1, np.random.randint(0, w)),
            (np.random.randint(0, h), 0),
            (np.random.randint(0, h), w - 1),
        ]
        center = edge_options[np.random.randint(0, 4)]

    cy, cx = center
    sigma = min(h, w) * sigma_ratio
    print(f"进入杂散光函数:max_intensity={max_intensity}, center=({cy},{cx}), sigma={sigma:.1f}")

    y_coords, x_coords = np.mgrid[0:h, 0:w]
    stray_light = max_intensity * np.exp(
        -((x_coords - cx) ** 2 + (y_coords - cy) ** 2) / (2 * sigma ** 2)
    )
    if image.ndim == 3:
        stray_light = stray_light[:, :, np.newaxis]

    return np.clip(image.astype(np.float32) + stray_light, 0, 255).astype(np.uint8)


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
                                 max_images=500, sigma=0.45, add_blur=False, blur_sigma=1.0,
                                 add_noise=False, noise_sigma=0.0,
                                 add_stray=False, stray_intensity_range=(30, 80), stray_sigma_ratio=0.4, stray_p=0.9):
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
            add_blur, blur_sigma,
            add_noise, noise_sigma,
            add_stray, stray_intensity_range, stray_sigma_ratio, stray_p
        )
    
    print(f"数据集生成完成！共生成 {generated_count} 个样本")
    print(f"图像: {images_dir} ({len(os.listdir(images_dir))} 文件)")
    print(f"JSON: {jsons_dir} ({len(os.listdir(jsons_dir))} 文件)")
    print(f"掩码: {masks_dir} ({len(os.listdir(masks_dir))} 文件)")
    
    return generated_count


def generate_single_sample_gaussian(id, points, main_star_label, images_dir, jsons_dir, masks_dir, 
                                    image_size=256, original_size=800, sigma=0.45,add_blur=False, blur_sigma=1.0,
                                    add_noise=False, noise_sigma=0.0,
                                    add_stray=False, stray_intensity_range=(30, 80), stray_sigma_ratio=0.4, stray_p=0.9):
    """
    生成单个样本的所有文件 - 使用2D高斯PSF模型
    """
    try:
        # 计算缩放因子
        scale_factor = image_size / original_size
        
        # 提取坐标和灰度值
        if points.shape[1] >= 6:
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            gray_values = points[:, 2]
            motion_params = points[:, 3:6]
        else:
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            gray_values = np.ones(len(points)) * 128
            motion_params = np.zeros((len(points),3))
        
        # 坐标缩放
        x_coords_scaled = x_coords * scale_factor
        y_coords_scaled = y_coords * scale_factor
        
        # 将星点中心对齐到最近的像素中心
        # 这样可以保证高斯分布的对称性
        # 像素[n]的中心坐标是 n+0.5
        #x_coords_centered = np.round(x_coords_scaled) + 0.5
        #y_coords_centered = np.round(y_coords_scaled) + 0.5
        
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

            if add_blur: 
                if points.shape[1] >=6 and points[i,3]>0.001:
                    Lxy= points[i,3] * scale_factor
                    sina = points[i,4]
                    cosa = points[i,5]
                    gaussian_psf, (x_min, x_max, y_min, y_max) = \
                    generate_blur_gaussian_psf(x_center, y_center, amplitude, blur_sigma, Lxy, sina, cosa, image_size)
                else:
                    gaussian_psf, (x_min, x_max, y_min, y_max) = \
                    generate_gaussian_psf(x_center, y_center, amplitude, sigma, image_size)
            else:
                gaussian_psf, (x_min, x_max, y_min, y_max) = \
                    generate_gaussian_psf(x_center, y_center, amplitude, sigma, image_size)
            
            # 每个PSF独立归一化到其灰度值
            if gaussian_psf.size > 0:
                psf_max = gaussian_psf.max()
                if psf_max > 0:
                    # 叠加到图像
                    star_image[y_min:y_max, x_min:x_max] += gaussian_psf
        
        # 限制最大值为255（处理重叠星点的饱和）
        if add_stray and np.random.random() < stray_p:
            star_image_uint8 = np.clip(star_image, 0, 255).astype(np.uint8)
            star_image_uint8 = add_stray_light_noise(
                star_image_uint8,
                max_intensity=np.random.uniform(stray_intensity_range[0], stray_intensity_range[1]),
                sigma_ratio=stray_sigma_ratio
            )
            if add_noise:
                star_image_uint8 = add_gaussian_noise(star_image_uint8, noise_sigma)
        elif add_noise:
            star_image_uint8 = add_gaussian_noise(star_image, noise_sigma)
        else:
            star_image_uint8 = np.clip(star_image, 0, 255).astype(np.uint8)
        # 创建三通道RGB图像（灰度图的三通道值相同）
        
        
        # 保存图像（背景黑色，星点亮）
        image_path = os.path.join(images_dir, f'{id}.png')
        Image.fromarray(star_image_uint8).save(image_path)
        
        # ===== 生成掩码和JSON =====
        # 生成二值掩码（使用原始方法：标记星点中心位置）
        binary_mask = np.zeros((image_size, image_size), dtype=np.uint8)
        
        # 整数坐标
        x_coords_int = x_coords_scaled.astype(int)
        y_coords_int = y_coords_scaled.astype(int)
        
        position_data = {
            'image_id': int(id),
            'main_star_label': str(main_star_label),
            'image_size': image_size,
            'original_size': original_size,
            'scale_factor': float(scale_factor),
            'num_stars': len(x_coords_int),
            'stars': []
        }
        
        valid_stars = 0
        used_positions = set()
        
        for i, (x, y, gray) in enumerate(zip(x_coords_int, y_coords_int, gray_values)):
            x_clipped = np.clip(x, 0, image_size - 1)
            y_clipped = np.clip(y, 0, image_size - 1)
            
            position_key = (x_clipped, y_clipped)
            
            if position_key not in used_positions:
                binary_mask[y_clipped, x_clipped] = 255
                
                position_data['stars'].append({
                    'star_id': i,
                    'x': int(x_clipped),
                    'y': int(y_clipped),
                    'gray_value': float(gray),
                    'x_original': float(points[i, 0]),
                    'y_original': float(points[i, 1]),
                    #'x_scaled': float(x_coords_scaled[i]),
                    #'y_scaled': float(y_coords_scaled[i]),
                    #'x_centered': float(x_coords_centered[i]),
                    #'y_centered': float(y_coords_centered[i])
                    'motion_blur_Lxy': float(points[i, 3]),  # L_xy
                    'motion_blur_sin_a': float(points[i, 4]),  # sin_a
                    'motion_blur_cos_a': float(points[i, 5]),  # cos_a
                    'has_motion_blur': float(points[i, 3]) > 0.001  # 是否有运动模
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
            motion_info = ""
            if points.shape[1] >= 6:
                motion_stars = np.sum(points[:, 3] > 0.001)
                motion_info = f", 运动模糊星点={motion_stars}"
            print(f"样本 {id}: 成功生成 {valid_stars} 个有效星点, "
                  f"图像峰值={star_image_uint8.max():.2f}, "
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
    parser.add_argument("--add_blur", action="store_true", default=False,
                    help="是否添加运动模糊效果")
    parser.add_argument("--blur_sigma", type=float, default=1.0,
                    help="运动模糊的高斯扩散sigma值(控制垂直方向的扩散程度)")


    parser.add_argument("--add_stray", action="store_true", default=False,
                    help="Add stray light (uneven background) noise to images.")
    parser.add_argument("--stray_intensity_range", type=float, nargs=2, default=[30, 80],
                    help="Range of stray light max intensity (default: 30 80).")
    parser.add_argument("--stray_sigma_ratio", type=float, default=0.4,
                    help="Gaussian spread ratio of stray light relative to image size (default: 0.4).")
    parser.add_argument("--stray_p", type=float, default=0.9,
                    help="Probability of applying stray light to each image (default: 0.9).")
    args = parser.parse_args()
    args.stray_intensity_range = sorted(args.stray_intensity_range)
    args.stray_p = min(max(args.stray_p, 0.0), 1.0)
    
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
    print(f"PSF模型: 2D高斯分布")
    print(f"PSF参数: σ={sigma} 像元")
    print(f"像元大小: 16μmx16μm (论文设定)")
    print(f"输出目录: {output_dir}")
    print(f"总样本数: {len(points)}")
    print(f"计划生成: {total_images}")
    print(f"运动模糊配置: 启用={args.add_blur}, blur_sigma={args.blur_sigma}")
    print(f"高斯噪声: 启用={args.add_noise}, noise_sigma={args.noise_sigma}")
    print(f"杂散光噪声: 启用={args.add_stray}, max_intensity_range={args.stray_intensity_range}, sigma_ratio={args.stray_sigma_ratio}, p={args.stray_p}")
    if points and len(points) > 0:
        print(f"Points feature dimension: {points[0].shape[1]}")
    
    # 分析数据集中灰度值的分布
    all_gray_values = []
    all_original_coords = []
    all_motion_Lxy = []
    all_motion_sin_a = []
    all_motion_cos_a = []
    for i, point_array in enumerate(points[:total_images]):
        if isinstance(point_array, list):
            point_array = np.array(point_array)
        
        if len(point_array) == 0:
            continue
            
        if point_array.shape[1] >= 6:
            gray_vals = point_array[:, 2]
            x_coords = point_array[:, 0]
            y_coords = point_array[:, 1]
            all_motion_Lxy.extend(point_array[:, 3])
            all_motion_sin_a.extend(point_array[:, 4])
            all_motion_cos_a.extend(point_array[:, 5])
        else:
            gray_vals = np.ones(len(point_array)) * 128
            x_coords = point_array[:, 0]
            y_coords = point_array[:, 1]
        
        all_gray_values.extend(gray_vals)
        all_original_coords.extend(zip(x_coords, y_coords))
    
    if all_gray_values:
        all_gray_values = np.array(all_gray_values)
        all_original_coords = np.array(all_original_coords)
    
    if all_motion_Lxy:
        all_motion_Lxy = np.array(all_motion_Lxy)
        all_motion_sin_a = np.array(all_motion_sin_a)
        all_motion_cos_a = np.array(all_motion_cos_a)
    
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
    
    # 运动模糊
    print(f"\n=== 运动模糊参数统计 ===")
    if len(all_motion_Lxy) > 0:
        # 计算有运动模糊的星点（不是样本！）
        nonzero_mask = all_motion_Lxy > 0.001
        motion_blur_points = np.sum(nonzero_mask)
        
        
        print(f"有运动模糊的星点比例: {motion_blur_points/len(all_motion_Lxy):.3f}")
        
        if motion_blur_points > 0:
            print(f"L_xy统计:")
            print(f"  非零最小值: {all_motion_Lxy[nonzero_mask].min():.6f}")
            print(f"  非零最大值: {all_motion_Lxy[nonzero_mask].max():.6f}")
            print(f"  非零平均值: {all_motion_Lxy[nonzero_mask].mean():.6f}")
            print(f"  运动模糊星点数: {motion_blur_points}")
            
            # 运动方向统计
            print(f"运动方向统计:")
            print(f"  sin_a范围: [{all_motion_sin_a[nonzero_mask].min():.3f}, {all_motion_sin_a[nonzero_mask].max():.3f}]")
            print(f"  cos_a范围: [{all_motion_cos_a[nonzero_mask].min():.3f}, {all_motion_cos_a[nonzero_mask].max():.3f}]")
        else:
            print(f"L_xy统计: 所有星点都无运动模糊")
    else:
        nonzero_mask = np.array([])
        motion_blur_points = 0
        print("无运动模糊参数")

    
    # 生成扁平结构数据集
    print(f"\n开始生成高斯PSF数据集...")
    print(f"运动模糊设置: add_blur={args.add_blur}, blur_sigma={args.blur_sigma}")
    generated_count = create_flat_structure_dataset(
        dataset, output_dir, image_size, original_size, args.limit, sigma,
        args.add_blur, args.blur_sigma,
        args.add_noise, args.noise_sigma,
        args.add_stray, args.stray_intensity_range, args.stray_sigma_ratio, args.stray_p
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
                "noise_added": args.add_noise,
                "noise_sigma": args.noise_sigma if args.add_noise else 0.0,
                "noise_stray_light": {
                    "enabled": args.add_stray,
                    "max_intensity_range": args.stray_intensity_range if args.add_stray else [0.0, 0.0],
                    "sigma_ratio": args.stray_sigma_ratio if args.add_stray else 0.0,
                    "p": args.stray_p if args.add_stray else 0.0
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
            "motion_blur_statistics": {
            "total_points": len(all_motion_Lxy) if len(all_motion_Lxy) > 0 else 0,
            "points_with_motion": int(motion_blur_points) if 'motion_blur_points' in locals() else 0,
            "motion_blur_ratio": float(motion_blur_points/len(all_motion_Lxy)) if len(all_motion_Lxy) > 0 and 'motion_blur_points' in locals() else 0.0,
            "L_xy": {
                "min": float(all_motion_Lxy[nonzero_mask].min()) if len(all_motion_Lxy) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0,
                "max": float(all_motion_Lxy[nonzero_mask].max()) if len(all_motion_Lxy) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0,
                "mean": float(all_motion_Lxy[nonzero_mask].mean()) if len(all_motion_Lxy) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0
            },
            "sin_a_range": [
                float(all_motion_sin_a[nonzero_mask].min()) if len(all_motion_sin_a) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0, 
                float(all_motion_sin_a[nonzero_mask].max()) if len(all_motion_sin_a) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0
            ],
            "cos_a_range": [
                float(all_motion_cos_a[nonzero_mask].min()) if len(all_motion_cos_a) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0,
                float(all_motion_cos_a[nonzero_mask].max()) if len(all_motion_cos_a) > 0 and 'nonzero_mask' in locals() and np.sum(nonzero_mask) > 0 else 0.0
            ]
            },
            "motion_blur_config": {
                "enabled": args.add_blur,
                "blur_sigma": float(args.blur_sigma) if args.add_blur else 0.0,
                "description": "沿着运动方向均匀分布,垂直方向高斯扩散,blur_sigma控制垂直方向的扩散程度"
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
