# WMNavigation Worktree 迁移包说明

本文档说明如何把当前 `sio-lio` 作为迁移包下载到新机器，并在完成系统环境安装后直接运行。

## 迁移包目标

迁移包保留当前可运行闭环需要的内容：

- `src/semantic_lio_fusion/`：ROS package、在线语义、搜索、巡检、可视化和工具脚本。
- `src/WMNavigation/ambiguous_bt_planner/`：模糊指令到行为树/任务序列的规划模块。
- `assets/`：Gazebo office world、地图和模型资产。
- `workspaces/gazebo_office_validation/`：当前 office 验证场景、smart_car 模型、巡检路线、语义存储目录。
- `deps/`：Grounded-SAM、ConceptGraph、本地权重、micromamba 环境、ROS catkin 工作空间产物。
- `openclaw/`：QQBot/OpenClaw 本地桥接运行目录。
- `remote-desktop/`、`configs/`、`scripts/`、`docs/`：VNC、运行配置、启动脚本和说明文档。

迁移包排除以下可再生成内容：

- 顶层运行日志和缓存：`runtime/logs/*`、`runtime/cache/*`。
- VNC 日志：`remote-desktop/logs/*`。
- office 场景运行日志：`workspaces/gazebo_office_validation/runtime_logs/*`。
- 搜索运行日志：`workspaces/gazebo_office_validation/autonomous_search_logs/latest/*`。
- ConceptGraph 单次运行产物：`workspaces/gazebo_office_validation/conceptgraph_native_online/runs/*`。
- OpenClaw 历史会话和 gateway pid。
- Python `__pycache__`、`.pyc`、测试缓存等临时文件。

## 新机器系统依赖

工作树内包含业务源码、模型权重、OpenClaw 目录和 micromamba 环境，但宿主机仍必须提供系统级依赖：

- Ubuntu 20.04 或与 ROS Noetic/Gazebo 11 兼容的 Linux 环境。
- ROS Noetic，要求存在 `/opt/ros/noetic/setup.bash`。
- Gazebo 11，要求存在 `/usr/share/gazebo-11/setup.bash`。
- NVIDIA 驱动和 CUDA 可用 GPU，建议 `nvidia-smi` 正常。
- Python 3、Node.js、npm。
- VNC/桌面工具：`Xvfb`、`x11vnc`、`openbox`。
- 常用命令：`bash`、`zip`、`unzip`、`ss`、`rg`。
- 可访问模型/API 的网络环境和有效 API key。

## 解压位置

推荐仍解压到：

```bash
/path/to/sio-lio
```

当前脚本已经支持自动推导工作树根目录，也可以解压到其他路径。若解压到其他路径，直接在该目录执行脚本即可；必要时可显式设置：

```bash
export WORKTREE_ROOT=/your/path/sio-lio
```

## 解压后第一步

进入工作树并执行路径准备和自检：

```bash
cd /path/to/sio-lio
bash scripts/prepare_local_paths.sh
bash scripts/post_unpack_check.sh
```

`prepare_local_paths.sh` 会做三件事：

- 创建运行日志、缓存和场景运行目录。
- 刷新 OpenClaw 配置里的本机工作区路径。
- 修正关键脚本和 micromamba 可执行权限。

`post_unpack_check.sh` 只做检查，不启动 Gazebo，不杀进程。

## 启动完整系统

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
```

启动链路包括：

1. OpenClaw gateway。
2. ROS master。
3. Gazebo office world 和 smart_car。
4. 8 线 2D 点云转换。
5. 轻量栅格地图实时构建。
6. Grounded-SAM 常驻检测服务。
7. ConceptGraph 在线语义对象/SceneGraph 更新。
8. QQBot 指令桥接。
9. 未知环境搜索、目标确认、自动巡检。
10. 5903 主流程可视化和 5904 任务推理反馈可视化。

## VNC

默认端口：

- `localhost:5903`：主流程地图/RGB/导航状态。
- `localhost:5904`：任务推理、行为树、模型反馈。

密码文件：

```text
configs/vnc/vnc-password.txt
```

## 验证运行

```bash
cd /path/to/sio-lio
bash scripts/verify_runtime.sh
```

关键期望：

- 5903、5904、11311、11345、8765、18789 相关端口按需监听。
- `/semantic_lio_fusion/search_status` 能收到状态。
- OpenClaw channel probe 能返回 QQBot 状态。
- 初始状态应为 `WAIT_FOR_INSTRUCTION`，没有 QQ 指令前不应出现全局/局部规划目标线。

## 发送测试指令

QQ 中发送：

```text
我想找一个冰箱
```

期望流程：

1. QQBot/OpenClaw 接收自然语言指令。
2. `openclaw_qqbot_instruction_bridge.py` 发布到 `/semantic_lio_fusion/qqbot_instruction`。
3. 顶层模型解析为搜索冰箱任务。
4. 若语义图已有冰箱候选，直接导航验证；否则基于已知栅格和 frontier 探索。
5. Grounded-SAM/ConceptGraph 识别到冰箱后，世界模型确认目标。
6. 目标确认后直接进入已探索地图内巡检模式。

也可通过 ROS 手动发布测试：

```bash
source /opt/ros/noetic/setup.bash
rostopic pub -1 /semantic_lio_fusion/qqbot_instruction std_msgs/String \
"{data: '{\"instruction\":\"我想找一个冰箱\",\"source\":\"manual_test\"}'}"
```

## 停止系统

```bash
cd /path/to/sio-lio
bash scripts/stop_all.sh --include-openclaw
```

## 重新打包

若修改项目后需要重新生成迁移 zip：

```bash
cd /path/to/sio-lio
bash scripts/make_migration_package.sh
```

输出文件默认在工作树上级目录，命名格式：

```text
sio-lio_migration_YYYYMMDD_HHMMSS.zip
```

可指定输出：

```bash
ZIP_PATH=/root/Public/sio-lio_migration.zip bash scripts/make_migration_package.sh
```

## 注意事项

- `deps/` 体积很大，是本项目可离线运行的关键依赖，不应随意删除。
- `openclaw/.openclaw/openclaw.json` 可能包含 QQBot 配置。迁移给他人前应检查是否需要更换 AppID、secret 或 API key。
- API key 不应写入公开文档；新机器应通过环境变量或私有 env 文件配置。
- catkin 编译产物中可能保留旧路径。当前启动脚本优先使用源码路径和 `WORKTREE_ROOT`，迁移后若发现 ROS 包路径异常，可在新机器上重新构建 `deps/liosam3_ws`。
- 如果 GPU 不可用，Grounded-SAM/ConceptGraph 仍可能启动失败或速度不可接受。
