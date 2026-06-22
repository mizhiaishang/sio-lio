# scripts

这里是工作树级运行入口。

| 脚本 | 作用 |
|---|---|
| `start_all.sh` | 启动 OpenClaw gateway 后进入主 demo |
| `start_detached.sh` | 后台启动完整系统，并写入 `runtime/logs/` |
| `restart_all.sh` | 停止旧进程后重新启动 |
| `stop_all.sh` | 停止当前项目相关 ROS/Gazebo/VNC/感知进程 |
| `verify_runtime.sh` | 检查端口、搜索状态和 OpenClaw channel |

常用：

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
```

停止：

```bash
bash scripts/stop_all.sh --include-openclaw
```
