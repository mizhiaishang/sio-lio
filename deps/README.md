# deps

这里保存第三方依赖、模型权重和本地 Python 环境。它体积很大，但不属于主要业务源码。

| 路径 | 作用 |
|---|---|
| `Grounded-Segment-Anything/` | Grounded-SAM 源码和权重 |
| `conceptgraph/` | ConceptGraph 源码和环境变量 |
| `conceptgraph_weights/` | ConceptGraph/CLIP 权重 |
| `conceptgraph_wheels/` | 离线安装 wheel |
| `micromamba-bin/` | micromamba 可执行文件 |
| `micromamba-root/` | conceptgraph 环境 |
| `LLaVA/`、`LLaVA-7B/` | 本地视觉语言模型相关文件 |
| `liosam3_ws/` | 当前 ROS catkin 工作空间产物 |

日常开发优先修改：

```text
src/semantic_lio_fusion/
```

只有在感知服务、ConceptGraph 环境、模型权重或 ROS 编译产物出问题时，才需要进入 `deps/`。
