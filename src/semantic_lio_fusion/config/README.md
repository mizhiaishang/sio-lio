# config

这里保存 ROS package 内部配置。

| 文件/目录 | 职责 |
|---|---|
| `autonomous_search.yaml` | 搜索、reasoner、验证、BTGen、自动巡检配置 |
| `pointcloud_bev_move_base/` | move_base、costmap、TEB 配置 |

工作树级路径、端口和依赖位置在：

```text
../../configs/runtime/runtime.env
```

修改速度、规划器、frontier、模型参数时，先判断属于 ROS 节点参数还是工作树环境变量。
