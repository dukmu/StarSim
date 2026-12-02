# StarSim

StarSim 生成理想针孔相机的合成星图。它提供快速灰度渲染 `simple` 和带电子数及探测器噪声的 `physics` 两种模式。两种模式共用星表、投影、姿态传播和拖尾标签，可以生成独立图像或连续帧序列。

## 运行

从 StarSim 目录运行。Python 3.10 及以上，依赖见 [requirements.txt](requirements.txt)。在已有的 `nn` 环境中可直接运行。演示配置使用固定种子的随机星表，生成 1024 × 1024、15° 视场、0.1 s 曝光的弱杂散光图。亮边每次曝光增加最多 15 e⁻/px，此值用于对照。

```bash
conda activate nn
python cli.py -c config/demo_1024_15deg.yaml --seed 21 -n 1 -o /tmp/starsim-demo
python utils/download_catalog.py hip --max-mag 6.2 --output assets/hipparcos_v6p2.csv
python cli.py -c config/simple_realistic.yaml -n 1 -o /tmp/starsim-simple --seed 21
python video_cli.py -c config/video_physics.yaml -n 3 -o /tmp/starsim-video --workers 1 --seed 21
PYTHONPATH=.. python -m pytest -q
```

- 单张入口输出 ADU PNG、星点 JSON 和使用的 YAML。默认也输出 FITS 和预览。物理 FITS 的像素是扣除偏置后的电子数，简单模式 FITS 的像素是 ADU。
- 视频入口输出按帧编号的 ADU PNG 和 JSON 序列，可用 `video_viewer.py` 播放。
- `config/*_clean.yaml` 适合检查几何和标签。物理模式仍采样星光散粒噪声。
- `config/*_realistic.yaml` 展示运动和杂散光。`config/match_skytwin.yaml` 是跨模拟器对照配置。单独使用时把 `catalog.path` 改成自己的 Gaia 局部 CSV 路径。
- 默认单张和视频预设读取本地 `assets/hipparcos_v6p2.csv`。下载一次后可离线运行。运行测试另需 pytest。

## 星表

`StarSim.core.load_catalog(config, seed=None)` 是统一入口，返回 `(stars, path)`。`stars` 的四列为赤经（度）、赤纬（度）、星等和源编号。正式星表的源编号以字符串读取，元数据中的 `catalog_id` 保留完整字符串。

```bash
python utils/download_catalog.py sao --max-mag 6.2
python utils/download_catalog.py hip --max-mag 6.2
python utils/download_catalog.py hip --input /path/to/hip_main.dat --output /tmp/hip.csv
```

下载器使用 CDS/VizieR，生成可由两种入口直接使用的 CSV。也可以直接传入原始 SAO 或 Hipparcos 文件，或提供具有对应列的 Gaia CSV。[星表来源与历元](assets/README.md)

## 文档

- [配置格式和参数单位](docs/configuration.md)
- [模拟流程与输出](docs/flow.md)
- [运动模糊模型与回归验证](docs/physics_motion_blur.md)
- [核心模块](docs/core_modules.md)
