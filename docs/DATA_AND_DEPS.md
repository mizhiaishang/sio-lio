# 数据和依赖说明

## 依赖目录

`deps/` 是当前工作树最大的部分，约 45G。它不是业务代码，但属于完整可运行闭环的一部分。

| 路径 | 内容 |
|---|---|
| `deps/Grounded-Segment-Anything/` | Grounded-SAM 源码和权重 |
| `deps/conceptgraph/` | ConceptGraph 源码和环境配置 |
| `deps/conceptgraph_weights/` | ConceptGraph/CLIP 相关权重 |
| `deps/conceptgraph_wheels/` | 离线 Python wheel |
| `deps/micromamba-bin/` | micromamba 可执行文件 |
| `deps/micromamba-root/` | conceptgraph Python 环境 |
| `deps/LLaVA/` 和 `deps/LLaVA-7B/` | 保留的本地视觉语言模型相关内容 |
| `deps/liosam3_ws/` | 当前 ROS catkin 工作空间产物，提供 semantic_lio_fusion 节点可执行安装路径 |

不要把 `deps/` 当成需要重点学习的业务源码。除非修依赖环境，否则日常修改主要在 `src/semantic_lio_fusion/`。

## 场景资产

| 路径 | 内容 |
|---|---|
| `assets/gazebo_office_dataset/extracted/service.world` | Gazebo office world |
| `assets/gazebo_office_dataset/extracted/map/` | 保留地图资产 |
| `workspaces/gazebo_office_validation/nonlight_models/smart_car/` | smart_car Gazebo 模型 |

## 运行工作区

`workspaces/gazebo_office_validation/` 是当前 office 验证场景的运行区。

| 路径 | 内容 |
|---|---|
| `planning/office_patrol_route_move_base_executable.yaml` | 巡检路线 |
| `conceptgraph_native_online/keyframes/` | 在线 keyframes |
| `conceptgraph_native_online/record3d_dataset/` | ConceptGraph native 输入数据集 |
| `semantic_lio_store/scene_graph/` | SceneGraph active version 和版本文件 |
| `semantic_lio_store/online_semantic_objects/` | 在线语义对象缓存 |
| `runtime_logs/` | 当前场景日志 |
| `autonomous_search_logs/latest/` | 搜索任务日志 |

## 可再生成内容

以下内容可以删除后由运行过程再生成，但删除前建议先停止系统：

- `runtime/logs/*`
- `runtime/cache/*`
- `remote-desktop/logs/*`
- `workspaces/gazebo_office_validation/runtime_logs/*`
- `workspaces/gazebo_office_validation/autonomous_search_logs/latest/*`
- Python `__pycache__/`
- `.pyc`

以下内容不要随意删除：

- `deps/`
- `assets/gazebo_office_dataset/`
- `workspaces/gazebo_office_validation/nonlight_models/`
- `workspaces/gazebo_office_validation/planning/`
- `src/semantic_lio_fusion/`
- `openclaw/`
- `configs/`

## 迁移时的最小保留

若迁移到新机器，至少保留：

```text
README.md
TRIMMED_SCOPE.md
docs/
scripts/
configs/
src/
assets/
workspaces/
deps/
openclaw/
remote-desktop/
```

同时新机器必须安装或恢复：

- ROS Noetic；
- Gazebo 11；
- CUDA/NVIDIA 驱动；
- Python 和 Node 基础运行环境；
- VNC 相关系统工具；
- API key 和网络访问配置。
