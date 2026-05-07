# Physics Motion Blur

## 功能说明

在 physics 成像模型下，曝光期间星点相对传感器存在相对运动（卫星姿态变化），motion blur 通过在曝光时间内对星点轨迹进行分段子采样实现。

## 实现原理

### 物理模型

卫星恒定角速度 `w = [wx, wy, wz]` rad/s，曝光时间 `T` 秒。星点在惯性坐标系中位置固定，但相机本体旋转导致星点在像素平面上移动。

### 四元数解析解

对于恒定角速度，四元数随时间演化的闭式解为：

```
q(t) = [sin(||w||*t/2) * w/||w||, cos(||w||*t/2)]
```

- `w/||w||` 是旋转轴单位向量
- `||w||*t` 是时间 t 内的旋转角度
- q4（标量分量）在最后

### 子帧采样流程

1. 将曝光时间 `T` 划分为 `N` 个子帧，`dt = T / N`
2. 对每个子帧 `i`（时间 `t_i = (i + 0.5) * dt`，取中点）：
   - 计算精确四元数 `q(t_i)`
   - 转换为旋转矩阵 `A_BI`
   - 用 `A_BI` 重新投影所有星点到当前姿态
   - 渲染子帧（光子噪声独立采样）
3. 累积所有子帧的电子计数

```
                         t=0              t=T
Exposure T:  |------------|------|------|------|
             subframe 0   SF1    SF2    SF3   ...
                          mid    mid    mid
```

## 关键代码

### `_quaternion_at_time`

```python
def _quaternion_at_time(self, w: np.ndarray, t: float) -> np.ndarray:
    """计算时刻 t 的四元数（解析解）"""
    w_norm = np.linalg.norm(w)
    if w_norm < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0])  # 恒定姿态（无旋转）
    angle = w_norm * t
    axis = w / w_norm
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])
```

### `_render_with_motion_blur`

```python
def _render_with_motion_blur(self, projected_stars, physics_sensor,
                             ra_0, dec_0, roll_deg,
                             wx_rad_s, wy_rad_s, wz_rad_s, exposure_time_s):
    w = np.array([wx_rad_s, wy_rad_s, wz_rad_s])
    n_subframes = max(2, int(exposure_time_s / physics_sensor.sub_frame_dt_s))
    dt = exposure_time_s / n_subframes

    accumulated = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                          dtype=np.float64)

    for i in range(n_subframes):
        t = (i + 0.5) * dt  # 子帧中点
        q = self._quaternion_at_time(w, t)
        A_BI = q_to_a(q)

        current_stars = projected_stars.reproject(A_BI, physics_sensor, ra_0, dec_0, roll_deg)

        sub_image = np.zeros((physics_sensor.image_size, physics_sensor.image_size),
                            dtype=np.float64)
        self._render_stars_to_image(sub_image, current_stars, physics_sensor, dt)
        accumulated += sub_image

    return accumulated
```

## 配置关联

`noise_chain` 中的 `motion_blur` 配置项控制 motion blur 行为：

```yaml
noise_chain:
  - type: motion_blur
    wx_rad_range: [-0.035, 0.035]   # X轴角速度范围 rad/s
    wy_rad_range: [-0.035, 0.035]   # Y轴角速度范围
    wz_rad_range: [-0.005, 0.005]   # Z轴（光轴）角速度范围
    p: 0.5                          # 启用概率
```

角速度在 `generate_one_image` 中按均匀分布从 `wx_rad_range` 等范围采样。

## 已知问题

### 最亮星的非对称拖尾

最亮的星（vmag ~4.3）显示为一侧非常亮、另一侧暗的轨迹。

复现

```
python cli.py -o ./output --num-images 10 --config config/physics_realistic.yaml --workers 8 --seed 8990
/home/shefrin/StarSim/output/images/00000.png
```

可能原因：
1. **ADC 量化效应**：8-bit ADC，FWC=8500 电子，每级约 33 电子。亮星电子计数跨越多个量化 bins，子帧采样位置不同导致不对称。
2. **出界损失**：星点移出传感器边界时，只损失一侧能量。
3. **泊松噪声非对称性**：对于亮源，泊松分布近似对称，但有限子帧数导致采样密度不均匀。

下一步排查方向：在小传感器（32x32）上隔离测试，检查量化前（浮点电子计数）是否存在不对称性。
