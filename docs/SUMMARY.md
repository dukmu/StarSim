# StarSim 文档

## 目录结构

```
docs/
├── SUMMARY.md              # 本文件，文档索引
├── configuration.md        # 配置文件详解
├── core_modules.md         # 核心模块说明
├── flow.md                 # 整体数据流程
└── physics_motion_blur.md  # Physics Motion Blur 专题
```

## 内容索引

### 1. [配置文件详解](configuration.md)
- `config/physics_realistic.yaml` 每个字段的含义
- sensor、physics、noise_chain 各参数的作用
- motion_blur 配置项说明

### 2. [核心模块说明](core_modules.md)
- `core/` 目录下各文件的功能
- 关键类和函数的说明
- 模块间的依赖关系

### 3. [整体数据流程](flow.md)
- 从配置到图像生成的完整流程
- CLI 入口到输出的数据流
- 各组件的调用顺序

### 4. [Physics Motion Blur 专题](physics_motion_blur.md)
- 四元数解析解原理
- 子帧采样实现
- 已知问题说明
