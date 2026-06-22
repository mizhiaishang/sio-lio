# 工作树分工总览

本文档定义当前工作树的职责边界。后续学习、迁移和继续开发时，优先按这里的分层查找。

## 顶层目录职责

| 目录 | 职责 | 是否属于核心运行 |
|---|---|---|
| `scripts/` | 启动、停止、验证完整系统 | 是 |
| `configs/` | 工作树级环境变量、VNC 配置 | 是 |
| `src/semantic_lio_fusion/` | 当前项目核心源码和 ROS package | 是 |
| `assets/` | Gazebo office world 和只读地图资产 | 是 |
| `workspaces/` | office 场景运行工作区、巡检路线、语义存储、日志 | 是 |
| `deps/` | ConceptGraph、Grounded-SAM、LLaVA、权重、micromamba 环境 | 是 |
| `openclaw/` | QQBot/OpenClaw 网关和会话桥接 | 是 |
| `remote-desktop/` | 5903/5904 VNC、桌面辅助控制 | 是 |
| `runtime/` | 当前启动产生的日志、pid 和缓存 | 可再生成 |
| `docs/` | 学习、运行链路、模块说明 | 文档 |

## 核心运行入口

| 入口 | 作用 |
|---|---|
| `scripts/start_all.sh` | 启动 OpenClaw gateway，并进入主 demo 脚本 |
| `scripts/start_detached.sh` | 后台启动完整系统，适合长期运行 |
| `scripts/restart_all.sh` | 停止旧进程后重新启动 |
| `scripts/stop_all.sh --include-openclaw` | 停止 Gazebo、ROS、VNC、感知服务和 OpenClaw |
| `scripts/verify_runtime.sh` | 检查端口、ROS 状态和 OpenClaw channel |

## 业务源码边界

`src/semantic_lio_fusion/` 是唯一需要重点学习和修改的业务源码目录。内部职责如下：

| 子目录 | 职责 |
|---|---|
| `launch/` | ROS launch 编排入口 |
| `config/` | 搜索、move_base、TEB、costmap 配置 |
| `ros/scripts/` | ROS 节点脚本和 dashboard 入口 |
| `semantic_lio_fusion/navigation/` | 世界模型、frontier、搜索控制、reasoner、ROS adapter |
| `semantic_lio_fusion/tasks/` | 模糊指令解析、BTGen 适配、行为树执行、动作原语 |
| `semantic_lio_fusion/perception/` | Grounded-SAM 服务端和检测后端 |
| `semantic_lio_fusion/semantics/` | ConceptGraph native 调用、导入和 SceneGraph 生成 |
| `semantic_lio_fusion/store/` | SceneGraph 文件存储 |
| `semantic_lio_fusion/planning/` | 语义代价地图相关逻辑 |
| `semantic_lio_fusion/datasets/` | ConceptGraph Record3D 数据集适配 |
| `semantic_lio_fusion/geometry/` | 坐标变换工具 |
| `tools/` | Gazebo/ROS 辅助工具 |

## 数据目录边界

| 路径 | 内容 |
|---|---|
| `assets/gazebo_office_dataset/extracted/service.world` | Gazebo office 世界文件 |
| `workspaces/gazebo_office_validation/nonlight_models/smart_car/` | smart_car 模型 |
| `workspaces/gazebo_office_validation/planning/office_patrol_route_move_base_executable.yaml` | 巡检路线 |
| `workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/` | 当前 SceneGraph 存储 |
| `workspaces/gazebo_office_validation/conceptgraph_native_online/` | 在线 ConceptGraph keyframes 和 Record3D 数据 |
| `workspaces/gazebo_office_validation/runtime_logs/` | 场景运行日志 |
| `runtime/logs/` | 顶层启动日志和 pid |

## 不建议随意移动的目录

以下目录被脚本、launch 或第三方工具以路径形式引用，移动前必须同步修改 `configs/runtime/runtime.env`、launch 文件和脚本：

- `deps/`
- `src/semantic_lio_fusion/`
- `workspaces/gazebo_office_validation/`
- `assets/gazebo_office_dataset/`
- `openclaw/`

当前分装策略是保持可运行路径稳定，通过文档和职责边界让工作树清晰，而不是为了形式移动目录导致启动链断裂。
