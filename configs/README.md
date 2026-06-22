# configs

这里保存工作树级配置，不是 ROS package 内部配置。

| 路径 | 作用 |
|---|---|
| `runtime/runtime.env` | 完整系统启动时使用的路径、端口、模型、感知和搜索环境变量 |
| `vnc/passwd` | x11vnc 认证文件 |
| `vnc/vnc-password.txt` | VNC 明文密码说明 |
| `openclaw/` | 预留 OpenClaw 配置目录 |

ROS 节点参数和导航参数在：

```text
src/semantic_lio_fusion/config/
```
