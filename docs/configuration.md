# 配置文件详解

## 完整配置示例

```yaml
# 渲染模式：simple 或 physics
imaging_model: "physics"

sensor:
  image_size: 512          # 图像尺寸（像素，正方形）
  focal_length_mm: 16.0     # 焦距（毫米）
  fov_deg: 15.0            # 视场角（度）

physics:
  # 光学参数
  aperture_radius_mm: 16.0       # 入瞳半径（毫米），影响光通量
  optical_efficiency: 0.85      # 光学透过率（0-1）
  quantum_efficiency: 0.7       # 传感器量子效率（0-1），光子转电子比例
  v_bandwidth_um: 0.089         # V波段带宽（微米）

  # 探测器参数
  fwc_electrons: 8500           # 满阱容量（电子数）
  bit_depth: 8                  # ADC 位数（8bit = 0-255）
  dark_current_eps: 340.0      # 暗电流（电子/像素/秒）
  read_noise_electrons: 283.0   # 读出噪声 RMS（电子）

  # PSF 和运动模糊
  sigma_psf: 1.2                # 高斯 PSF 标准差（像素）
  sub_frame_dt_s: 0.005         # motion blur 子帧时长（秒）
  exposure_time_range: [0.5, 1.0]  # 曝光时间随机范围（秒）

noise_chain:
  - type: motion_blur            # 运动模糊（渲染阶段实现）
    wx_rad_range: [-0.035, 0.035]  # X轴角速度范围（弧度/秒）
    wy_rad_range: [-0.035, 0.035]  # Y轴角速度范围
    wz_rad_range: [-0.005, 0.005]  # Z轴（光轴）角速度范围
    p: 0.5                       # 启用概率（0-1）

  - type: gaussian              # 高斯噪声
    mean: 0.0
    sigma: 0.02
    p: 1.0

  - type: salt_pepper           # 椒盐噪声
    density: 0.00001
    p: 1.0

  - type: stray_light          # 杂散光
    max_intensity: 30.0
    sigma_ratio: 0.25
    p: 1.0

camera_pose:
  ra_range: [0.0, 360.0]        # 视轴赤经范围（度）
  dec_range: [-85.0, 85.0]      # 视轴赤纬范围（度）
  roll_range: [0.0, 360.0]      # 绕光轴旋转范围（度）

catalog:
  type: sao
  path: assets/sao_sample_vmag6.2_th019.csv
```

## 字段详解

### imaging_model

**值**: `"simple"` 或 `"physics"`

- `simple`：简单模型，星等直接映射为灰度值，无光子统计
- `physics`：物理模型，基于光子通量和传感器物理特性的真实渲染

### sensor 组

| 字段 | 类型 | 说明 |
|------|------|------|
| `image_size` | int | 输出图像尺寸（宽高相同，单位像素） |
| `focal_length_mm` | float | 镜头焦距，影响视场大小和像素尺度 |
| `fov_deg` | float | 对角线视场角（度） |

### physics 组（仅 imaging_model=physics 时生效）

| 字段 | 类型 | 说明 |
|------|------|------|
| `aperture_radius_mm` | float | 入瞳半径，决定集光面积 A=πr² |
| `optical_efficiency` | float | 光学系统透过率，损失因子 |
| `quantum_efficiency` | float | 量子效率，光子→电子转换比例 |
| `v_bandwidth_um` | float | V波段有效带宽（μm），用于光子通量计算 |
| `fwc_electrons` | float | 满阱容量，像素最大容纳电子数 |
| `bit_depth` | int | ADC 位数，决定量化级数 2^n |
| `dark_current_eps` | float | 暗电流（电子/像素/秒），热噪声源 |
| `read_noise_electrons` | float | 读出噪声 RMS（电子），ADC 噪声 |
| `sigma_psf` | float | PSF 高斯半径（像素），影响星点扩散大小 |
| `sub_frame_dt_s` | float | motion blur 子帧时长（秒），越小越精细但越慢 |
| `exposure_time_range` | list[2] | 曝光时间随机范围 [min, max]（秒） |

### noise_chain 组

各类型噪声在渲染后按顺序施加。

#### motion_blur

运动模糊效果，在渲染阶段通过子帧重投影实现。

| 字段 | 类型 | 说明 |
|------|------|------|
| `wx_rad_range` | list[2] | X轴角速度范围（弧度/秒），绕相机 X 轴 |
| `wy_rad_range` | list[2] | Y轴角速度范围（弧度/秒） |
| `wz_rad_range` | list[2] | Z轴角速度范围（弧度/秒），绕光轴旋转 |
| `p` | float | 启用概率，1.0 = 必定启用，0.5 = 50%概率启用 |

**注意**：`motion_blur` 的角速度参数在 `camera_pose` 中也有独立的固定值定义。当前实现优先从 `noise_chain.motion_blur` 采样（支持概率），若未配置则回退到 `camera_pose` 中的固定值。

#### gaussian

加性高斯噪声。

| 字段 | 类型 | 说明 |
|------|------|------|
| `mean` | float | 高斯噪声均值 |
| `sigma` | float | 高斯噪声标准差 |
| `p` | float | 启用概率 |

#### salt_pepper

椒盐噪声（随机坏点）。

| 字段 | 类型 | 说明 |
|------|------|------|
| `density` | float | 坏点密度（0-1），表示被污染像素比例 |
| `p` | float | 启用概率 |

#### stray_light

杂散光污染，模拟传感器内的光学串扰。

| 字段 | 类型 | 说明 |
|------|------|------|
| `max_intensity` | float | 最大杂散光强度 |
| `sigma_ratio` | float | 杂散光空间分布的相对标准差 |
| `p` | float | 启用概率 |

### camera_pose 组

| 字段 | 类型 | 说明 |
|------|------|------|
| `ra_range` | list[2] | 视轴赤经范围（度） |
| `dec_range` | list[2] | 视轴赤纬范围（度） |
| `roll_range` | list[2] | 绕光轴旋转角度范围（度） |

### catalog 组

| 字段 | 类型 | 说明 |
|------|------|------|
| `type` | string | 星表类型，目前支持 `"sao"` |
| `path` | string | 星表 CSV 文件路径（相对于项目根目录） |
