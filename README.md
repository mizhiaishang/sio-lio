# WMNavigation Worktree

这是当前项目的可运行工作树。它已经从历史工程中裁剪，只保留未知环境语义搜索、在线建图、QQ 指令接入、目标确认和自动巡检闭环需要的内容。

## 当前闭环

1. Gazebo office 仿真启动 smart_car。
2. `/smart_car/scan` 转换为 8 线 2D 点云 `/smart_car/lidar_8line/points`。
3. 轻量栅格建图发布 `/semantic_lio_fusion/lio_occupancy_grid`。
4. Grounded-SAM 服务常驻 GPU，ConceptGraph 在线构建语义对象和 SceneGraph。
5. OpenClaw QQBot 接收模糊指令并转发到 ROS。
6. 顶层模型解析指令，行为树执行搜索、导航、目标验证和失败回退。
7. 目标确认完成后，自动切入已探索地图内巡检。
8. 5903 展示主流程地图、RGB、语义和导航状态；5904 展示任务推理、行为树和模型反馈。

## 工作树分工

```text
sio-lio/
  README.md                 # 当前入口文档
  TRIMMED_SCOPE.md           # 裁剪范围和保留范围
  docs/                     # 学习、分工、运行链路说明
  scripts/                  # 一键启动、停止、验证入口
  configs/                  # 工作树级运行配置，包含 runtime.env 与 VNC 密码
  src/semantic_lio_fusion/  # 当前业务源码和 ROS package
  assets/                   # Gazebo world、地图等只读仿真资产
  workspaces/               # 当前 office 场景的模型、巡检路线、运行数据和语义库
  deps/                     # 第三方源码、模型权重、micromamba 环境和离线 wheel
  openclaw/                 # QQBot/OpenClaw 本地桥接运行目录
  remote-desktop/           # VNC 桌面辅助脚本和日志
  runtime/                  # 当前启动脚本产生的顶层运行日志和 pid
```

更细的职责说明见 [docs/WORKTREE_GUIDE.md](docs/WORKTREE_GUIDE.md)。

## 快速启动

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
```

VNC:

- `localhost:5903`
- `localhost:5904`

验证:

```bash
cd /path/to/sio-lio
bash scripts/verify_runtime.sh
```

停止:

```bash
cd /path/to/sio-lio
bash scripts/stop_all.sh --include-openclaw
```

## 推荐学习顺序

1. 先读 [docs/WORKTREE_GUIDE.md](docs/WORKTREE_GUIDE.md)，理解目录分工。
2. 再读 [docs/RUNTIME_PIPELINE.md](docs/RUNTIME_PIPELINE.md)，理解完整运行链路。
3. 然后读 [docs/SOURCE_MODULES.md](docs/SOURCE_MODULES.md)，按模块进入源码。
4. 修改或排障前读 [docs/OPERATIONS.md](docs/OPERATIONS.md)。

## 系统依赖边界

工作树内保留了当前业务直接引用的源码、配置、Gazebo 资产、模型权重和 OpenClaw 目录。宿主机仍需要提供：

- ROS Noetic；
- Gazebo 11；
- CUDA/NVIDIA 驱动；
- Python、Node、系统字体和基础桌面工具；
- 已配置好的网络/API key 环境。

也就是说，删除工作树外的普通项目文件不应影响本项目；但不能删除系统级 ROS、Gazebo、CUDA、显卡驱动、Python/Node 基础运行时。
