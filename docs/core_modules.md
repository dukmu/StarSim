# 核心模块

| 路径 | 职责 |
| --- | --- |
| `core/configuration.py` | 两个入口共用的 YAML 校验、单张曝光和运动参数读取 |
| `core/star_catalog.py` | SAO、Hipparcos、通用 CSV、Gaia 和随机星表，像面坐标变换 |
| `utils/download_catalog.py` | 下载或转换 CDS 原始 SAO、Hipparcos，生成统一 CSV |
| `core/motion.py` | 视场扫掠选星、三轴姿态传播、PSF 子曝光积分、拖尾真值 |
| `core/star_image.py`、`core/psf.py` | 简单灰度模式及高斯 PSF |
| `core/physics_star_image.py`、`core/physics_psf.py` | 物理曝光、像元解析 PSF 积分、分块探测器处理 |
| `core/sensor.py`、`core/physics_sensor.py` | 几何、测光零点、电子数率、满阱和 ADC |
| `noise/simplenoise.py`、`pipeline/pipeline.py` | 可组合噪声、三种杂散光形态和两级注入 |
| `core/image_with_meta.py` | 图像、星点、姿态及附加真值 |
| `core/fits_writer.py` | TAN WCS、物理标定、预览拉伸 |
| `cli.py`、`video_cli.py` | 单张和连续图像序列，逐帧随机种子和并行输出 |

`core/attitude.py` 保留独立的四元数工具。顶层的 `draw_*.py`、`multi_noise.py` 等为早期实验入口，数据生成从两套 CLI 进入共同渲染流程。
