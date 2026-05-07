# 整体数据流程

## 端到端流程概述

```
用户命令行
    │
    ▼
cli.py 解析参数 ──────────────────────────────────────────────┐
    │                                                        │
    ▼                                                        │
1. 加载配置 (YAML)                                            │
    │                                                        │
    ▼                                                        │
2. 创建渲染器 + 传感器 (renderer_factory.py)                   │
    │                                                        │
    ▼                                                        │
3. 构建噪声 Pipeline (pipeline.py)                            │
    │                                                        │
    ▼                                                        │
4. 并行生成 N 张图像 (ProcessPoolExecutor)                     │
    │                                                        │
    ├── 每个 worker:                                          │
    │    ▼                                                   │
    │    a. 采样相机姿态 (ra, dec, roll)                       │
    │    ▼                                                   │
    │    b. 采样曝光时间                                       │
    │    ▼                                                   │
    │    c. 采样角速度 (wx, wy, wz) from motion_blur config   │
    │    ▼                                                   │
    │    d. 渲染星图 (PhysicsStarImage.generate)              │
    │    │                                                   │
    │    │  ┌─────────────────────────────────────┐          │
    │    │  │ 如果 imaging_model == "physics":    │          │
    │    │  │   1. 物理光子渲染                    │          │
    │    │  │   2. 暗电流 + 读出噪声               │          │
    │    │  │   3. ADC 量化                       │          │
    │    │  │   4. 通过 Pipeline 施加噪声链        │          │
    │    │  │ 否则:                                │          │
    │    │  │   1. 简单灰度渲染                    │          │
    │    │  │   2. 通过 Pipeline 施加噪声链        │          │
    │    │  └─────────────────────────────────────┘          │
    │    ▼                                                   │
    │    e. 保存 PNG + JSON 元数据                            │
    │                                                        │
    └────────────────────────────────────────────────────────┘
    │
    ▼
输出: ./output/images/*.png, ./output/jsons/*.json
```

## 详细步骤说明

### Step 1: 解析配置

```python
# cli.py
config = yaml.safe_load(open(args.config))
```

读取 YAML 配置文件，解析 `imaging_model`、`sensor`、`physics`、`noise_chain`、`camera_pose`、`catalog` 等所有配置节。

### Step 2: 创建渲染器

```python
# cli.py
renderer, sensor = create_renderer(config, rng=rng)
```

调用 `renderer_factory.py` 中的 `create_renderer`：

- `imaging_model == "physics"` → 创建 `PhysicsStarImage` + `PhysicsSensorParams`
- `imaging_model == "simple"` → 创建 `BaseStarImage` + `SensorParams`

### Step 3: 构建 Pipeline

```python
# cli.py
pipeline = Pipeline.from_config(config)
```

调用 `Pipeline.from_config`，遍历 `noise_chain` 配置：

```
noise_chain: [motion_blur, gaussian, salt_pepper, stray_light]
     │
     ├─ motion_blur: 跳过（renderer 渲染阶段处理，不进 Pipeline）
     │
     ├─ gaussian:   GaussianNoise(mean=x, sigma=x, p=x) → 添加到 Pipeline
     │
     ├─ salt_pepper: SaltPepperNoise(density=x, p=x) → 添加到 Pipeline
     │
     └─ stray_light: StrayLightNoise(...) → 添加到 Pipeline
```

### Step 4: 单张图像生成 (`generate_one_image`)

#### 4a. 采样相机姿态

```python
ra = rng.uniform(*pose_cfg['ra_range'])      # 例如 [0, 360]
dec = rng.uniform(*pose_cfg['dec_range'])     # 例如 [-85, 85]
roll = rng.uniform(*pose_cfg['roll_range'])   # 例如 [0, 360]
```

#### 4b. 采样曝光时间

```python
exposure = rng.uniform(*physics_cfg['exposure_time_range'])  # 例如 [0.5, 1.0]
```

#### 4c. 采样角速度（motion blur）

```python
noise_chain = config['noise_chain']
motion_blur_cfg = next(item for item in noise_chain if item['type'] == 'motion_blur')

p = motion_blur_cfg['p']
if p >= 1.0 or rng.random() < p:
    wx = rng.uniform(*motion_blur_cfg['wx_rad_range'])
    wy = rng.uniform(*motion_blur_cfg['wy_rad_range'])
    wz = rng.uniform(*motion_blur_cfg['wz_rad_range'])
else:
    wx = wy = wz = 0.0
```

#### 4d. 渲染星图

```python
img = renderer.generate_from_catalog(
    stars, sensor,
    ra_0=ra, dec_0=dec, roll_deg=roll,
    exposure_time_s=exposure,
    catalog_path=str(catalog_path),
    wx_rad_s=wx, wy_rad_s=wy, wz_rad_s=wz
)
```

**Physics 模型渲染流程**：

```
输入: 星表数据 (N, 4) [ra_deg, dec_deg, vmag, hr_id]

1. ProjectedStars.from_catalog()
   星表 → 天球惯性矢量 → 投影到图像平面像素坐标

2. 如果 wx=wy=wz=0（无运动）:
   → _render_static() 直接渲染所有星点

3. 如果有角速度:
   → _render_with_motion_blur()
       ├─ 计算子帧数 N = exposure / sub_frame_dt_s（至少2）
       ├─ 循环每个子帧:
       │   ├─ q = 解析四元数 at t_mid
       │   ├─ A = q_to_a(q)  # 旋转矩阵
       │   ├─ 星点用 A 重新投影
       │   ├─ 渲染 PSF（泊松光子噪声）
       │   └─ 累积电子计数
       └─ 返回累积图像

4. add_noise_and_quantize()
   ├─ 暗电流: dark_current_eps * exposure
   ├─ 读出噪声: read_noise_electrons * uniform(0,1)
   ├─ 叠加到图像
   └─ ADC 量化: floor(electrons * 255 / fwc)
```

#### 4e. 通过 Pipeline 施加剩余噪声

```python
if imaging_model == 'physics':
    img_for_noise = img.with_image(quantized.astype(np.float32))
    img = pipeline.run(img_for_noise, rng=rng)  # gaussian, salt_pepper, stray_light
    final_image = np.clip(img.image, 0, 255).astype(np.uint8)
else:
    img = pipeline.run(img, rng=rng)
    final_image = np.clip(img.image, 0, 255).astype(np.uint8)
```

#### 4f. 保存结果

```python
# 保存 PNG
Image.fromarray(final_image).save(f'{output_dir}/images/{id:05d}.png')

# 保存 JSON 元数据
metadata = {
    'image_id': id,
    'imaging_model': config['imaging_model'],
    'camera_pose': {'ra_deg': ra, 'dec_deg': dec, ...},
    'sensor': sensor.to_dict(),
    'wx_rad_s': wx, 'wy_rad_s': wy, 'wz_rad_s': wz,
    'star_count': len(img.star_coords),
    'star_vmag': img.star_vmag.tolist(),
    'stars': [{'x': p[0], 'y': p[1]} for p in img.star_coords],
    ...
}
json.dump(metadata, open(f'{output_dir}/jsons/{id:05d}.json', 'w'))
```

## 并行化

```python
work_items = [(i, config, stars, catalog_path, seed+i) for i in range(num_images)]

with ProcessPoolExecutor(max_workers=workers) as executor:
    futures = {executor.submit(generate_one_image, item): item[0] for item in work_items}
    for future in as_completed(futures):
        i, final_image, metadata = future.result()
        # 收集结果
```

每个 worker 进程独立创建自己的 `renderer`、`sensor`、`pipeline` 实例（避免共享状态），通过 `seed` 保证可复现性。

## 输出文件结构

```
output/
├── images/
│   ├── 00000.png      # 512x512 uint8 PNG
│   ├── 00001.png
│   └── ...
└── jsons/
    ├── 00000.json     # 元数据
    ├── 00001.json
    └── ...
```

## 两种渲染模式对比

| 特性 | Simple 模式 | Physics 模式 |
|------|------------|--------------|
| 成像模型 | vmag → 灰度 | 光子通量 + 泊松噪声 |
| Motion blur | shift-and-add 像素位移 | 四元数姿态演进 + 重投影 |
| 传感器噪声 | 仅 pipeline 高斯/椒盐 | 暗电流 + 读出噪声 + ADC 量化 |
| PSF | 固定 sigma 高斯 | 固定 sigma 高斯（physics_psf.py） |
| 计算成本 | 低 | 高（多子帧重投影） |
