# draw_blur_noise_fix.py 与 2048 simple 模型差异核对

> 历史核对笔记，记录早期 SAO 预设与离线脚本。当前默认星表、曝光模型和配置见 [StarSim 使用说明](README.md)。

## 1. 核对对象

本报告核对两个 2048 数据生成路径：

- `draw_blur_noise_fix.py`：基于旧 dataset points 的离线渲染脚本。
- `config/video_trackfeat_2048_highnoise.yaml` + simple 渲染链：当前 StarSim 配置化 2048 high-noise simple 模型。

当前 2048 simple high-noise 配置参数为：

| 项目 | 参数 |
| --- | --- |
| image_size | 2048 |
| PSF sigma | 1.0 px |
| Gaussian mean | 0.0 |
| Gaussian sigma | 0.045 |
| Gaussian count-space sigma | 0.045 * 255 = 11.48 counts |
| stray max_intensity | 45 counts |
| stray sigma_ratio | 0.22 |
| stray spatial sigma | 2048 * 0.22 = 450.56 px |
| stray probability | 1.0 |

## 2. 星点投影差异

simple 模型的星点投影更适合完整流水线验证。它从 SAO 星表读取 RA/Dec/Vmag，根据相机姿态、FOV 和图像尺寸投影到像平面；星点 JSON 与姿态真值、星表 ID 是一致的。因此它适合验证检测、识别和位姿解算闭环。

`draw_blur_noise_fix.py` 不做星表投影。它直接读取 dataset 中的 `points`，其中 `x/y/gray/Lxy/sin/cos` 已经预先给定。脚本只做 `image_size / original_size` 缩放，再用 Gaussian PSF 渲染。这适合复现旧检测训练数据格式，但不适合完整位姿 pipeline 的几何一致性验证。

关键差异：

| 项目 | fix 脚本 | simple 2048 |
| --- | --- | --- |
| 坐标来源 | dataset points | SAO 星表投影 |
| 亮度来源 | `points[:, 2]` 灰度值 | `255 / 2.51^(vmag - 5)` |
| 姿态真值 | 无内生几何关系 | 与相机姿态一致 |
| 星表 ID 一致性 | 依赖外部 dataset | 与 SAO catalog 一致 |
| 适合任务 | detector 训练/域增强 | pipeline 端到端验证 |

结论：fix 的星点生成逻辑对 detector 训练是合理的，对位姿闭环验证不充分。若目标是训练检测器，应重点对齐 PSF、噪声和灰度分布；若目标是验证 StarPipline 位姿，应优先使用 simple/video 配置化输出。

## 3. PSF 与星点大小

simple 2048 high-noise 使用 `sigma=1.0`。fix 脚本默认 `sigma=0.45`，这会让 2048 图上的星点更尖、更小，和当前 2048 simple high-noise 域不一致。

合理建议：

- 2048 detector 训练若要对齐 simple high-noise，应使用 `--sigma 1.0`。
- `sigma=0.45` 只适合保持旧 256/800 dataset 的小星点形态，不适合作为当前 2048 high-noise 默认。

## 4. 高斯噪声公式差异

simple 模型公式：

```text
noise_counts ~ Normal(mean * 255, sigma * 255)
image = image + noise_counts
```

2048 high-noise 中：

```text
mean = 0.0
sigma = 0.045
std = 11.48 counts
```

fix 脚本当前公式：

```python
image_float = image / 255
noise = randn(*shape) * sigma + 0.12
image = clip(image_float + noise, 0, 1) * 255
```

如果 `noise_sigma=0.045`，fix 的实际含义是：

```text
Gaussian std = 11.48 counts
background offset = 0.12 * 255 = 30.6 counts
```

这不是纯高斯噪声，而是“高斯噪声 + 固定背景抬升”。固定背景抬升可能有助于模拟亮背景，但不应混在 Gaussian noise 参数中，否则配置语义不清晰，也不等价于 simple high-noise。

合理性判断：

- `randn * sigma` 合理。
- `+0.12` 不应作为 Gaussian noise 默认项。
- 如果确实要背景偏置，应单独命名为 `background_offset`，并记录单位是归一化比例还是 counts。

## 5. 杂散光噪声差异

simple 2048 high-noise 杂散光：

```text
center: random image edge
max_intensity: 45 counts
sigma_ratio: 0.22
p: 1.0
```

fix 默认杂散光：

```text
center: random image edge
max_intensity: Uniform(30, 80) counts
sigma_ratio: 0.4
p: 0.9
```

2048 下空间尺度：

| 项目 | simple 2048 | fix 默认 |
| --- | ---: | ---: |
| peak intensity | 45 | 30-80 |
| sigma_ratio | 0.22 | 0.4 |
| spatial sigma | 450.56 px | 819.2 px |
| probability | 1.0 | 0.9 |

判断：

- 边缘高斯光斑模型本身合理。
- fix 的强度范围覆盖 simple 的 45 counts，但上限更强。
- fix 的 `sigma_ratio=0.4` 明显更宽，会接近大面积背景抬升，而不是 simple 当前的边缘杂散光形态。
- fix 的 `p=0.9` 会产生 10% 无杂散光样本；若目标是 high-noise 域一致，应设为 1.0。

建议 2048 对齐参数：

```text
--add_stray
--stray_intensity_range 45 45
--stray_sigma_ratio 0.22
--stray_p 1.0
```

如果用于鲁棒性增强而不是严格对齐，可以使用：

```text
--stray_intensity_range 35 55
--stray_sigma_ratio 0.18-0.28 的离散/随机范围
--stray_p 1.0
```

当前 fix 只支持固定 `stray_sigma_ratio`，若需要域随机化，应扩展为 range。

## 6. 噪声叠加顺序

simple 模型保持 count-space float32，噪声链依次叠加，最后才量化保存：

```text
render star image -> gaussian -> stray_light -> clip/save
```

fix 当前在启用 stray 时会先将星图 `clip` 为 uint8，再加 stray；如果再启用 Gaussian，又会把 uint8 归一化后叠加噪声。这会引入提前量化和截断，尤其对亮星饱和、背景叠加和后续噪声统计都有影响。

更合理的实现应保持：

```text
image = star_image_float32
image += gaussian_noise_counts
image += stray_light_counts
image = clip(image, 0, 255).astype(uint8)
```

即所有噪声都在 count-space 下叠加，最后一次性裁剪。

## 7. 当前 fix 脚本的实现问题

`draw_blur_noise_fix.py` 当前使用了 `args.add_noise` 和 `args.noise_sigma`，但 argparse 中没有定义 `--add_noise` 和 `--noise_sigma`。因此直接通过 CLI 运行会报 `AttributeError`。

这是功能性问题，和参数合理性无关。若该脚本要作为可复现实验入口，应补齐这两个参数，并明确 `noise_sigma` 的单位是归一化比例。

## 8. 推荐的 2048 对齐命令

在修复 CLI 参数后，若目标是尽量对齐 simple 2048 high-noise，推荐：

```bash
python draw_blur_noise_fix.py \
  --dataset_file <dataset.npy> \
  --output_dir <out_dir> \
  --image_size 2048 \
  --original_size 800 \
  --sigma 1.0 \
  --add_noise \
  --noise_sigma 0.045 \
  --add_stray \
  --stray_intensity_range 45 45 \
  --stray_sigma_ratio 0.22 \
  --stray_p 1.0
```

同时建议去掉 Gaussian 公式中的 `+0.12`。如果需要背景偏置，应另加参数：

```text
background_offset_counts: 0-30 counts
```

并且和 Gaussian noise 分开记录。

## 9. 总体结论

`draw_blur_noise_fix.py` 的方向合理：它把旧 points 数据集渲染脚本扩展到了杂散光和背景噪声场景，适合用于 detector 的域增强。

但它当前还不能直接视为 2048 simple high-noise 的等价生成器。主要偏差是：

1. 星点不是由 SAO 星表和相机姿态投影得到，几何闭环不完整。
2. 默认 PSF `sigma=0.45` 对 2048 偏小，应对齐到 `1.0`。
3. Gaussian 噪声公式含 `+0.12` 固定背景偏置，不等价于 simple 的零均值高斯噪声。
4. Stray light 默认 `sigma_ratio=0.4` 太宽，和 simple 2048 的 `0.22` 不一致。
5. Stray light 默认概率 `0.9` 与 high-noise 每帧启用的 `1.0` 不一致。
6. 噪声叠加中途转 uint8，不如 simple 的 count-space float32 管线稳定。
7. CLI 缺少 `--add_noise` / `--noise_sigma` 参数定义。

因此，fix 脚本适合作为 detector 训练增强工具，但建议按上述参数和公式修正后再作为 2048 high-noise 对齐数据源使用。完整 pipeline 验证仍应使用 StarSim simple/video 配置生成的数据。
