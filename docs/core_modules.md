# 核心模块说明

## 目录结构

```
core/
├── __init__.py              # 包导出
├── sensor.py                # 传感器几何参数
├── physics_sensor.py        # 物理传感器参数（继承 sensor.py）
├── physics_psf.py           # 物理 PSF 生成
├── physics_star_image.py   # 物理星图渲染器（核心）
├── star_catalog.py          # 星表加载和星点投影
├── image_with_meta.py       # 带元数据的图像封装
├── attitude.py              # 姿态数学（四元数、旋转矩阵）
├── psf.py                   # 简单 PSF 实现
├── star_image.py            # 简单星图渲染器
├── noise/                   # 噪声算子
│   ├── __init__.py
│   ├── registry.py          # 噪声算子注册表
│   └── simplenoise.py       # 各类噪声实现
├── pipeline/                # 噪声处理流水线
│   ├── __init__.py
│   └── pipeline.py          # Pipeline 类
└── renderer_factory.py      # 渲染器工厂函数
```

## 文件详解

### `sensor.py`

**作用**：定义传感器几何参数，不包含物理效应。

```python
@dataclass
class SensorParams:
    image_size: int = 2048          # 像素尺寸
    focal_length_mm: float = 50.0   # 焦距 mm
    fov_deg: float = 15.0           # 视场角 deg
    sensor_size_mm: float = field(init=False)   # 传感器对角线尺寸
    pixel_size_um: float = field(init=False)     # 像素大小 μm
    scale_factor: float = field(init=False)     # 像素尺度 rad/pixel
```

### `physics_sensor.py`

**作用**：继承 `SensorParams`，添加光学和探测器物理参数，以及光子通量计算方法。

**关键方法**：

| 方法 | 说明 |
|------|------|
| `v_band_photon_rate(vmag)` | 根据星等计算 V 波段光子到达率（ph/s） |
| `electrons_from_photons(photons)` | 光子→电子转换（乘以量子效率） |
| `adc_counts(electrons, rng)` | 电子→ADC 数字计数（含量化与饱和） |
| `dark_noise_electrons(exposure, rng)` | 暗电流+读出噪声生成 |

**光子通量计算**（Merline & Howell 1995）：
```
e_v = 1.085356e11 * 10^(-mag/2.5) ph/s/m²/μm
n_avg = e_v * A * ε * δλ
其中 A=πr² 为入瞳面积，ε 为光学效率，δλ 为带宽
```

### `physics_psf.py`

**作用**：生成物理 PSF 斑块，使用高斯模型在像素上的解析积分。

```python
class PhysicsGaussianPSF:
    def generate(self, cx, cy, brightness, image_size):
        """
        @param cx, cy: 星点中心（亚像素精度）
        @param brightness: 相对亮度（未使用，保留接口）
        @param image_size: 图像尺寸
        @return: (psf_patch, (x_min, x_max, y_min, y_max))
        """
```

**注意**：当前实现未使用 `brightness` 参数，亮度通过 `v_band_photon_rate` 在渲染器层面控制。

### `physics_star_image.py`

**作用**：物理星图渲染器核心，负责光子噪声渲染和 motion blur 集成。

**关键方法**：

| 方法 | 说明 |
|------|------|
| `generate(projected_stars, physics_sensor, ...)` | 主入口，生成带元数据的星图 |
| `_render_static(...)` | 静态渲染（无 motion blur） |
| `_render_with_motion_blur(...)` | 带 motion blur 的分段子帧渲染 |
| `_quaternion_at_time(w, t)` | 解析计算给定时刻的四元数 |
| `_render_stars_to_image(...)` | 将星点 PSF 渲染到图像（光子噪声） |
| `add_noise_and_quantize(...)` | 添加暗电流/读出噪声并量化到 ADC |
| `generate_from_catalog(...)` | 从星表数据直接生成星图的便捷封装 |

**`_render_with_motion_blur` 流程**：

```
1. 采样角速度 w = [wx, wy, wz]
2. 计算子帧数 N = exposure / sub_frame_dt_s（至少2帧）
3. 循环 i in [0, N):
   a. t = (i + 0.5) * dt  # 子帧中点时刻
   b. q = _quaternion_at_time(w, t)  # 解析四元数
   c. A = q_to_a(q)  # 转旋转矩阵
   d. 星点用 A 重新投影
   e. 渲染子帧（泊松光子噪声独立采样）
   f. 累积到输出图像
4. 返回累积图像
```

### `star_catalog.py`

**作用**：星表加载和天球坐标到像素坐标的投影。

**关键类**：

| 类 | 说明 |
|----|------|
| `StarCatalog` | 抽象基类 |
| `SAOCatalog` | 加载 SAO 星表 CSV（含预计算的 x,y,z 惯性矢量） |
| `RandomCatalog` | 生成随机分布的测试星表 |
| `ProjectedStars` | 已投影到图像平面的星点集合 |

**`ProjectedStars` 关键方法**：

| 方法 | 说明 |
|------|------|
| `from_catalog(catalog_stars, sensor, ra_0, dec_0, roll_deg)` | 从星表数据投影到给定姿态的图像 |
| `reproject(A_BI, sensor, ra_0, dec_0, roll_deg)` | 用新的旋转矩阵重新投影（motion blur 子帧用） |

### `image_with_meta.py`

**作用**：封装图像及其元数据，便于在 pipeline 中传递。

```python
@dataclass
class ImageWithMeta:
    image: np.ndarray              # 图像数据
    sensor: SensorParams          # 传感器参数
    ra_0, dec_0, roll_deg: float  # 相机姿态
    star_coords: np.ndarray       # 星点像素坐标
    star_vmag: np.ndarray         # 星等
    star_hr_id: np.ndarray       # 星表编号
    catalog_path: str             # 星表路径
```

### `attitude.py`

**作用**：姿态数学工具，提供四元数、旋转矩阵、Euler 角的相互转换和 RK4 积分。

**关键函数**：

| 函数 | 说明 |
|------|------|
| `q_to_a(q)` | 四元数 → 旋转矩阵（q4 为标量分量） |
| `a_dot(w, A)` | 旋转矩阵对时间的导数 |
| `q_dot(w, q)` | 四元数对时间的导数 |
| `rk4_kin(dt, w, x, flag)` | 姿态运动学 RK4 积分（rot/euler/quat） |
| `euler_from_quaternion(x,y,z,w)` | 四元数 → Euler 角 |

**注意**：`rk4_kin` 在 physics motion blur 中已不再使用（被解析解替代），但保留用于其他目的。

### `noise/simplenoise.py`

**作用**：实现各类噪声算子（Gaussian、SaltPepper、StrayLight）。

**关键类**：

| 类 | 说明 |
|----|------|
| `GaussianNoise` | 加性高斯噪声 |
| `SaltPepperNoise` | 椒盐噪声（随机坏点） |
| `StrayLightNoise` | 杂散光模拟 |

每个噪声类实现 `invoke(ImageWithMeta) -> ImageWithMeta` 接口。

### `pipeline/pipeline.py`

**作用**：将多个噪声算子按顺序串联成处理流水线。

**关键方法**：

| 方法 | 说明 |
|------|------|
| `from_config(config)` | 从 YAML 配置构建 Pipeline |
| `add(component)` | 添加噪声算子 |
| `run(img, rng)` | 顺序执行所有算子 |
| `NOISE_REGISTRY` | 噪声类型名到类的映射表 |

### `renderer_factory.py`

**作用**：根据配置创建合适的渲染器和传感器实例。

```python
def create_renderer(config, rng=None):
    """根据 imaging_model 创建 PhysicsStarImage 或 BaseStarImage"""
    if config.get('imaging_model') == 'physics':
        sensor = create_physics_sensor(config)
        sigma = physics_cfg.get('sigma_psf', 0.85)
        return PhysicsStarImage(sigma=sigma), sensor
    else:
        sensor = create_sensor(config)
        sigma = psf_cfg.get('sigma', 4.45)
        return BaseStarImage(psf=GaussianPSF(sigma=sigma)), sensor
```

## 模块依赖关系

```
cli.py
 ├── create_renderer()     → renderer_factory.py
 │    ├── PhysicsStarImage ← physics_star_image.py
 │    │    ├── PhysicsGaussianPSF ← physics_psf.py
 │    │    ├── ProjectedStars ← star_catalog.py
 │    │    └── q_to_a() ← attitude.py
 │    └── PhysicsSensorParams ← physics_sensor.py
 ├── Pipeline.from_config() → pipeline/pipeline.py
 │    └── NOISE_REGISTRY → noise/simplenoise.py
 └── SAOCatalog.load() ← star_catalog.py
```
