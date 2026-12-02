# 配置格式

两个 CLI 共用 YAML 格式。配置在生成帧前检查键名、取值和曝光范围。保留旧配置中的 `physics.exposure_time_range`、`camera_pose.exposure_time_range` 和 `noise_chain` 中的 `motion_blur` 写法。

## 模式、相机与星表

| 字段 | 支持的值 |
| --- | --- |
| `imaging_model` | `simple`（默认）或 `physics` |
| `sensor.image_size` | 正整数，方形图像的边长，px |
| `sensor.fov_deg` | 图像一条边对应的全视场角，度，介于 0 和 180 之间 |
| `sensor.focal_length_mm` | 正数，mm，与视场角和边长一起确定像元尺度 |
| `psf.sigma` | 简单模式高斯 PSF 标准差，px |
| `catalog.type` | `hip`（亦可写 `hipparcos`）、`sao`、`csv`、`gaia` 或 `random` |
| `catalog.path` | 绝对路径或相对于 StarSim 根目录的路径 |
| `catalog.namespace` | 输出中记录的星表及源编号体系，例如 `Gaia DR3` |
| `catalog.max_mag` | 可选的最暗星等阈值（含） |
| `catalog.n_stars` | 随机星表的星数，默认 5,000，使用 `--seed` 可复现 |

通用 CSV 和 Gaia CSV 读取 `source_id,ra,dec,magnitude`，或者用 `phot_g_mean_mag` 提供星等。`hip` 也支持原始 `hip_main.dat`，`sao` 也支持原始固定宽度文件和旧 `x,y,z,Vmag,HR` CSV。CSV 和原表可用 gzip。位置和星等直接使用所选表的历元及通带。用于多星表比较时，应在输入文件中对齐坐标历元和测光系统。

## 单张与视频

```yaml
camera_pose:
  ra_range: [142, 142]
  dec_range: [22, 22]
  roll_range: [27, 27]
  exposure_time_range_s: [0.25, 0.25]
motion_blur:
  p: 1.0
  wx_rad_range: [0, 0]
  wy_rad_range: [0.12, 0.12]
  wz_rad_range: [0, 0]
```

姿态范围用度，曝光范围用秒，三轴角速度范围使用相机坐标系和 rad/s。两个相同端点固定一个参数。没有 `motion_blur` 时也可在 `camera_pose` 设置固定的 `wx_rad_s`、`wy_rad_s`、`wz_rad_s`。静态帧的默认角速度为零。`--pose RA DEC ROLL` 覆盖姿态范围。可选的 `camera_pose.time` 使用带引号的 UTC 时间戳。

视频使用 `video.fps`、`video.exposure_time_s`、`video.start_time_s`、`video.initial_pose` 和 `video.motion`。初始姿态键为 `ra_deg`、`dec_deg`、`roll_deg`。视频速度为 `ra_rate_deg_s`、`dec_rate_deg_s`、`roll_rate_deg_s`，进入渲染前会换算成相机三轴速度。`video.simulate_motion_blur` 默认开启。`video.num_frames`、`video.workers`、`video.output_dir` 可由命令行覆盖。预设允许曝光跨越多个帧起点，用于采样重叠的曝光窗口。

## 物理传感器

| `physics` 字段 | 单位或含义 |
| --- | --- |
| `aperture_radius_mm`、`v_bandwidth_um` | 入瞳半径 mm、V 通带宽度 μm |
| `optical_efficiency`、`quantum_efficiency` | 光学透过率、量子效率，范围 0–1 |
| `zeropoint_mag` | 可选的探测零点，产生 1 e⁻/s 的星等。设置后直接按星等求电子数率 |
| `sigma_psf`、`sub_frame_dt_s` | 高斯标准差 px、运动子曝光时长上限 s |
| `fwc_electrons`、`dark_current_eps` | 满阱 e⁻、暗电流 e⁻/px/s |
| `read_noise_electrons` | 单次读出噪声标准差 e⁻ |
| `bit_depth`、`bias_adu`、`gain_e_per_adu` | ADC 位深 1–16、偏置 ADU、增益 e⁻/ADU。增益为 0 时按满阱和位深推导 |
| `shot_noise`、`adc_dither` | 泊松散粒采样和 ADC 抖动，默认开启。两者关闭且读噪声为 0 时，可生成确定性曝光对照 |

## 杂散光与噪声

```yaml
noise_chain:
  - type: stray_light
    stage: pre_adc
    profile: [gaussian, limb, ghost]
    sources: 2
    max_intensity: 1800
    sigma_ratio: 0.25
    axis_ratio: 0.75
    p: 1.0
```

| 参数 | 含义 |
| --- | --- |
| `type` | `stray_light` 按帧抽样边缘源，`smooth_stray_light` 按时间移动单个源。多个连续源可配置为多项 |
| `profile` | `gaussian` 高斯光斑、`limb` 边缘散射梯度、`ghost` 环形鬼影。`stray_light` 可在列表内为每个源独立抽样 |
| `stage` | 默认 `post_adc`，强度用 ADU。`pre_adc` 用于物理模式，峰值强度单位为 e⁻/px/s，乘曝光后采样泊松电子数 |
| `sigma_ratio` | 高斯宽度、散射衰减长度或鬼影半径与短边长度的比例 |
| `axis_ratio`、`angle_deg`、`ghost_width_ratio` | 椭圆轴比、方向角、鬼影环宽相对半径的比例 |
| `sources` | 随机分布的源数，配置强度在这些源之间均分 |
| `center_start`、`velocity` | 连续源的初始归一化位置和速度，单位为画幅、画幅/s |
| `oscillation`、`oscillation_hz` | 连续源的振幅（画幅）和频率（Hz） |
| `p` | 每帧启用该效果的概率 0–1，默认 1 |

`gaussian` 的 `mean`、`sigma` 以 ADC 满量程为单位，`salt_pepper` 的 `density` 控制随机亮脉冲密度。二者均在 ADC 后叠加。

## 输出与性能

```yaml
output:
  png_compress_level: 1
  fits: true
  preview: true
```

`png_compress_level` 的取值为 0–9，控制压缩耗时和文件大小，各档位像素值相同。`fits` 和 `preview` 控制单张入口的派生输出。只消费图像和标签时可关闭二者。固定 `--seed` 后，结果对 worker 数量保持一致。
