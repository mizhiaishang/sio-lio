# remote-desktop

这里保存 VNC 和桌面辅助相关内容。

| 文件/目录 | 作用 |
|---|---|
| `smart_car_velocity_controller.py` | Gazebo smart_car 速度控制辅助 |
| `logs/` | Xvfb、openbox、x11vnc 日志 |

当前 VNC：

| 端口 | 内容 |
|---|---|
| `5903` | 主 dashboard |
| `5904` | 行为树和模型反馈 dashboard |

VNC 配置来自：

```text
configs/runtime/runtime.env
configs/vnc/
```
