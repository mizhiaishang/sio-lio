# WMNavigation Worktree 项目架构说明

本文档描述当前工作区保留下来的最小可运行 ROS2 Humble 项目子集，包括项目定位、目录结构、启动链路、ROS2 节点、核心模块、执行逻辑、主要数据结构和运行产物。

## 1. 当前状态

当前仓库路径：

```bash
/mnt/zhuanyi/WMNavigation_Worktree
```

当前项目是一个基于 ROS2 Humble、Gazebo、Nav2、在线语义感知和行为树/LLM 任务规划的办公室场景智能车导航搜索系统。它的核心能力是：

1. 在 Gazebo 办公室场景中启动一辆 `smart_car`。
2. 将 Gazebo 位姿、激光雷达、RGB-D 相机等数据桥接到 ROS2。
3. 用轻量扫描建图节点生成 `/semantic_lio_fusion/lio_occupancy_grid`。
4. 用 Grounded-SAM/ConceptGraph 在线提取语义物体，并维护版本化 SceneGraph。
5. 用 Nav2 执行目标点导航。
6. 用 autonomous search 节点根据用户指令、语义对象和 frontier 探索结果选择下一步行动。
7. 通过 OpenClaw/QQBot 会话桥接运行时自然语言指令。
8. 任务完成后可按预设办公室巡逻路线继续巡检。

本机检查结果：

| 项目 | 状态 |
| --- | --- |
| ROS2 Humble | `/opt/ros/humble/setup.bash` 存在 |
| 当前仓库构建产物 | 根目录下当前没有 `install_ros2`、`build_ros2`、`log_ros2` |
| 首次启动行为 | `scripts/start_all.sh` 会进入运行脚本，由运行脚本自动 `colcon build` |
| 当前运行进程 | 未发现 `ros2`、`gzserver`、`semantic_lio_fusion`、Grounded-SAM、OpenClaw gateway 等相关运行进程 |
| 当前运行栈 | ROS2 Humble 是唯一项目运行栈 |

## 2. 顶层目录结构

```text
WMNavigation_Worktree/
├── assets/
│   └── gazebo_office_dataset/          # Gazebo 办公室世界、模型和数据集资产
├── configs/
│   ├── runtime/runtime.env             # 全局运行环境变量
│   └── vnc/passwd                      # VNC 密码文件
├── deps/                               # 外部依赖、模型权重、micromamba 环境
│   ├── Grounded-Segment-Anything/
│   ├── LLaVA/
│   ├── LLaVA-7B/
│   ├── conceptgraph/
│   ├── conceptgraph_weights/
│   ├── conceptgraph_wheels/
│   ├── micromamba-bin/
│   └── micromamba-root/
├── openclaw/                           # OpenClaw 网关、会话和 QQBot 运行时配置
├── remote-desktop/
│   └── smart_car_velocity_controller.py
├── scripts/
│   ├── start_all.sh                    # 项目总启动入口
│   └── stop_all.sh                     # 项目总停止入口
├── src/
│   ├── semantic_lio_fusion/            # 当前 ROS2 主包
│   └── WMNavigation/ambiguous_bt_planner/
│                                       # 模糊指令行为树规划器
└── workspaces/
    └── gazebo_office_validation/
        ├── nonlight_models/smart_car/  # smart_car Gazebo 模型
        └── planning/                   # 可执行巡逻路线
```

顶层只保留项目运行需要的入口脚本、ROS2 包、外部依赖、Gazebo 资产、OpenClaw 桥接和办公室验证工作区。运行时日志、缓存、在线语义结果和构建产物会在启动后生成。

## 3. 启动与停止方式

启动：

```bash
cd /mnt/zhuanyi/WMNavigation_Worktree
bash scripts/start_all.sh
```

停止：

```bash
cd /mnt/zhuanyi/WMNavigation_Worktree
bash scripts/stop_all.sh
```

停止时同时停止 OpenClaw gateway：

```bash
bash scripts/stop_all.sh --include-openclaw
```

### 3.1 启动入口 `scripts/start_all.sh`

`start_all.sh` 做的事情：

1. 计算 `WORKTREE_ROOT`。
2. 加载 `configs/runtime/runtime.env`。
3. 创建运行目录：
   - `runtime/logs`
   - `runtime/cache`
   - `remote-desktop/logs`
   - `workspaces/gazebo_office_validation/runtime_logs`
   - `workspaces/gazebo_office_validation/autonomous_search_logs/latest`
   - `workspaces/gazebo_office_validation/conceptgraph_native_online/runs`
4. 刷新 `openclaw/.openclaw/openclaw.json` 中的工作区路径。
5. 赋予 micromamba 和工具脚本可执行权限。
6. 如存在 `openclaw/bin/start-gateway`，后台启动 OpenClaw gateway。
7. 删除 `/tmp/openclaw_qqbot_instruction_bridge_seen.json`，让桥接节点重新识别会话指令。
8. 进入 `src/semantic_lio_fusion`，执行 `tools/run_mapping_semantic_planning_demo.sh`。

### 3.2 主运行脚本 `tools/run_mapping_semantic_planning_demo.sh`

该脚本是 ROS2/Gazebo/语义感知/Nav2 的实际启动编排入口。主流程为：

1. 加载 ROS2 Humble、Gazebo、工作区环境。
2. 如果 `install_ros2/setup.bash` 不存在，执行：

   ```bash
   colcon --log-base log_ros2 build \
     --base-paths "${PKG}" \
     --build-base build_ros2 \
     --install-base install_ros2
   ```

3. 启动 Xvfb 和 x11vnc，提供两个远程桌面：
   - 主地图/规划界面：`:3`，默认端口 `5903`
   - BT/LLM 反馈界面：`:4`，默认端口 `5904`
4. 启动 Gazebo server，默认世界为 `assets/gazebo_office_dataset/extracted/service.world`。
5. 生成/加载 `smart_car` 模型，并将其 spawn 到 Gazebo。
6. 启动 Gazebo 到 ROS2 的辅助进程：
   - `gazebo_model_state_pose_bridge.py`
   - `remote-desktop/smart_car_velocity_controller.py`
   - `scan_to_8line_cloud.py`
7. 初始化空 SceneGraphStore，避免语义地图节点启动时没有 active scene graph。
8. 启动 Grounded-SAM HTTP 感知服务。
9. 启动 ROS2 launch：`semantic_lio_fusion gazebo_semantic_search_runtime.launch.py`。
10. 启动两个 dashboard：
    - `mapping_semantic_planning_dashboard.py`
    - `bt_llm_feedback_dashboard.py`

### 3.3 停止入口 `scripts/stop_all.sh`

`stop_all.sh` 通过进程命令行模式匹配并终止运行时进程，覆盖 Gazebo、Nav2、语义观察器、自主搜索、Grounded-SAM 服务、dashboard、VNC/Xvfb、速度控制器等。默认不停止 OpenClaw gateway，传入 `--include-openclaw` 时才调用 `openclaw/bin/stop-gateway`。

## 4. 运行时环境变量

核心配置文件为：

```text
configs/runtime/runtime.env
```

关键变量：

| 变量 | 作用 |
| --- | --- |
| `WORKTREE_ROOT` | 当前仓库根目录 |
| `PKG` | ROS2 包目录，默认 `src/semantic_lio_fusion` |
| `OFFICE_WS` | 办公室验证工作区，默认 `workspaces/gazebo_office_validation` |
| `REMOTE_DESKTOP_ROOT` | dashboard/远程桌面辅助目录 |
| `OPENCLAW_ROOT` | OpenClaw 目录 |
| `EXTERNAL_DEPS_ROOT` | 外部依赖目录 |
| `WORLD_FILE` | Gazebo 世界文件 |
| `SMART_CAR_MODEL` | smart_car SDF 模型文件 |
| `VNC_PORT` | 主 dashboard VNC 端口，默认 `5903` |
| `BT_LLM_FEEDBACK_VNC_PORT` | BT/LLM dashboard VNC 端口，默认 `5904` |
| `POINTCLOUD_TOPIC` | 8 线点云输出，默认 `/smart_car/lidar_8line/points` |
| `USE_GAZEBO_TRUTH_POSE` | 是否使用 Gazebo 真值位姿 |
| `START_AUTONOMOUS_SEARCH` | 是否启动自主搜索 |
| `AUTONOMOUS_SEARCH_WAIT_FOR_RUNTIME_INSTRUCTION` | 是否等待运行时用户指令 |
| `AUTONOMOUS_SEARCH_AUTO_PATROL_ENABLED` | 是否在搜索任务后启动自动巡逻 |
| `ONLINE_SEMANTIC_OBSERVER_ENV_FILE` | ConceptGraph/Grounded-SAM 相关环境变量文件路径 |
| `AUTONOMOUS_SEARCH_LLM_MODEL` | LLM 默认模型名 |
| `AUTONOMOUS_SEARCH_VLM_MODEL` | VLM 默认模型名 |

涉及 API key 或模型服务地址的值应放在外部 env 文件中，项目文档不记录密钥内容。

## 5. ROS2 包结构

ROS2 主包：

```text
src/semantic_lio_fusion/
├── CMakeLists.txt
├── package.xml
├── pyproject.toml
├── config/
│   ├── autonomous_search.yaml
│   └── nav2/nav2_params.yaml
├── launch/
│   ├── autonomous_search.launch.py
│   ├── gazebo_semantic_search_runtime.launch.py
│   └── pointcloud_bev_nav2.launch.py
├── ros/scripts/
│   ├── autonomous_search_node.py
│   ├── bt_llm_feedback_dashboard.py
│   ├── execute_patrol_route.py
│   ├── lightweight_scan_mapper.py
│   ├── mapping_semantic_planning_dashboard.py
│   ├── online_semantic_observer.py
│   ├── openclaw_qqbot_instruction_bridge.py
│   └── scan_to_8line_cloud.py
├── semantic_lio_fusion/
│   ├── domain.py
│   ├── geometry/
│   ├── navigation/
│   ├── perception/
│   ├── planning/
│   ├── semantics/
│   ├── store/
│   └── tasks/
└── tools/
    ├── conceptgraph_encode_text.py
    ├── create_nonlight_smart_car_model.py
    ├── gazebo_model_state_pose_bridge.py
    ├── run_grounded_sam_perception_service.sh
    ├── run_mapping_semantic_planning_demo.sh
    ├── run_with_respawn.sh
    └── write_empty_scene_graph.py
```

`package.xml` 声明的运行依赖包括 `rclpy`、`std_msgs`、`sensor_msgs`、`geometry_msgs`、`nav_msgs`、`visualization_msgs`、`gazebo_msgs`、`tf2_ros`、`tf_transformations`、`action_msgs`、`nav2_msgs`、`nav2_bringup`、`navigation2`、`gazebo_ros`、`cv_bridge`、`message_filters` 和 `python3-yaml`。

`CMakeLists.txt` 使用 `ament_cmake` 和 `ament_cmake_python`，安装 Python package，并将 ROS2 可执行脚本安装到 `lib/semantic_lio_fusion`。

## 6. Launch 架构

### 6.1 `gazebo_semantic_search_runtime.launch.py`

这是主 launch 文件。它声明所有运行时参数，并启动以下内容：

1. 静态 TF：
   - `smart_car/base_link -> smart_car/lidar_link`
   - `smart_car/base_link -> smart_car/imu_link`
   - `smart_car/base_link -> smart_car/depth_camera_link`
   - `smart_car/base_link -> smart_car/front_camera_link`
2. `lightweight_scan_mapper.py`
3. `pointcloud_bev_nav2.launch.py`
4. `autonomous_search.launch.py`
5. `openclaw_qqbot_instruction_bridge.py`
6. `online_semantic_observer.py`
7. 可选 `gazebo_model_state_pose_bridge.py`

主要默认话题：

| 数据 | 默认话题 |
| --- | --- |
| RGB 图像 | `/smart_car/depth_camera/rgb/image_raw` |
| Depth 图像 | `/smart_car/depth_camera/depth/image_raw` |
| CameraInfo | `/smart_car/depth_camera/depth/camera_info` |
| Odom | `/smart_car/odom` |
| CmdVel | `/smart_car/cmd_vel` |
| Scan | `/smart_car/scan` |
| 占据栅格 | `/semantic_lio_fusion/lio_occupancy_grid` |
| 语义对象 JSON | `/semantic_lio_fusion/semantic_objects` |
| 搜索状态 | `/semantic_lio_fusion/search_status` |
| QQBot 指令 | `/semantic_lio_fusion/qqbot_instruction` |

### 6.2 `pointcloud_bev_nav2.launch.py`

该 launch 引入 Nav2 官方 `nav2_bringup/launch/navigation_launch.py`，并做 cmd_vel remap：

```text
/cmd_vel -> /smart_car/cmd_vel
cmd_vel  -> /smart_car/cmd_vel
```

Nav2 参数文件为：

```text
src/semantic_lio_fusion/config/nav2/nav2_params.yaml
```

### 6.3 `autonomous_search.launch.py`

该 launch 启动唯一节点：

```text
semantic_lio_fusion_autonomous_search
```

可配置项包括目标类别、是否等待运行时指令、是否执行导航、是否做验证、Nav2 action 名称、BTGen 参数、LLM/VLM 参数、日志目录和自动巡逻参数。

## 7. ROS2 节点与话题

| 节点/脚本 | 输入 | 输出 | 作用 |
| --- | --- | --- | --- |
| `gazebo_model_state_pose_bridge.py` | `/model_states`、`/gazebo/model_states` | `/smart_car/odom`、TF `world -> smart_car/base_link` | 将 Gazebo model state 转成 ROS2 odom 和 TF |
| `smart_car_velocity_controller.py` | `/smart_car/cmd_vel` | Gazebo set model state；可选 `/smart_car/odom` | 用速度指令驱动 Gazebo 中的 smart_car |
| `scan_to_8line_cloud.py` | `/smart_car/scan` | `/smart_car/lidar_8line/points` | 将二维 LaserScan 扩展成 8 线 PointCloud2 |
| `lightweight_scan_mapper.py` | `/smart_car/scan`、`/smart_car/odom`、SceneGraphStore | `/semantic_lio_fusion/lio_occupancy_grid`、`/semantic_lio_fusion/fused_costmap`、`/semantic_lio_fusion/semantic_object_costmap`、`/semantic_lio_fusion/object_markers`、`/semantic_lio_fusion/semantic_objects`、`/semantic_lio_fusion/status` | 生成在线占据地图，叠加语义对象并发布地图/marker/JSON |
| `online_semantic_observer.py` | RGB、Depth、CameraInfo、Odom | `/semantic_lio_fusion/online_semantic_observer/status`、`/semantic_lio_fusion/online_semantic_observer/detections`、SceneGraphStore | 缓存 RGB-D keyframe，调用 Grounded-SAM，周期运行 ConceptGraph，更新 SceneGraph |
| `autonomous_search_node.py` | 占据地图、Odom、语义对象、在线 detections、QQBot 指令、RGB 图像 | `/semantic_lio_fusion/search_decision`、`/semantic_lio_fusion/search_status`、`/semantic_lio_fusion/search_markers`、`/semantic_lio_fusion/task_plan`，并调用 Nav2 `NavigateToPose` | 自主搜索、语义目标导航、frontier 探索、验证和任务执行 |
| `openclaw_qqbot_instruction_bridge.py` | OpenClaw session files | `/semantic_lio_fusion/qqbot_instruction` | 监听 QQBot 会话文件并发布 JSON 指令 |
| `execute_patrol_route.py` | 巡逻 YAML、Nav2 action、Odom | `/semantic_map/patrol_execution_status`、`/semantic_map/active_patrol_goal`、`/smart_car/cmd_vel` | 执行办公室巡逻路线 |
| `mapping_semantic_planning_dashboard.py` | 地图、marker、状态、图像等 | VNC 图形界面 | 展示地图、语义对象、任务状态 |
| `bt_llm_feedback_dashboard.py` | 任务计划、搜索状态、日志 | VNC 图形界面 | 展示行为树、LLM/VLM 和执行反馈 |
| `grounded_sam_service.py` | HTTP 请求 | HTTP 响应 | 提供 `/health`、`/detect`、`/conceptgraph_detections`、`/clip_text` |

## 8. 主执行逻辑

完整运行链路如下：

1. 用户执行 `bash scripts/start_all.sh`。
2. 项目加载 `runtime.env`，准备日志、缓存、OpenClaw workspace。
3. `run_mapping_semantic_planning_demo.sh` 检查 `install_ros2/setup.bash`，不存在则自动构建 ROS2 包。
4. Gazebo 加载办公室世界 `service.world`。
5. `smart_car` 模型被生成并 spawn 到 Gazebo。
6. 速度控制器订阅 `/smart_car/cmd_vel`，把 Nav2 输出变成 Gazebo 模型运动。
7. 位姿桥发布 `/smart_car/odom` 和 `world -> smart_car/base_link` TF。
8. `scan_to_8line_cloud.py` 从 `/smart_car/scan` 生成 8 线点云兼容输出。
9. `write_empty_scene_graph.py` 初始化空 SceneGraphStore。
10. Grounded-SAM HTTP 服务在 micromamba `conceptgraph` 环境中启动。
11. 主 launch 启动轻量建图、Nav2、自主搜索、OpenClaw 桥接和在线语义观察器。
12. `lightweight_scan_mapper.py` 使用 scan/odom 生成占据栅格。
13. Nav2 使用占据栅格作为全局地图，使用 scan 作为局部障碍源。
14. `online_semantic_observer.py` 从 RGB-D 和 odom 中缓存 keyframe，调用 Grounded-SAM 检测对象。
15. 在线观察器将检测结果投影成 3D 片段，并写入 SceneGraphStore。
16. 当 keyframe 数量满足阈值后，在线观察器异步运行 native ConceptGraph，生成更完整的对象图和关系图。
17. `lightweight_scan_mapper.py` 周期读取 active SceneGraph，把对象投影到 2D 地图并发布语义 JSON、marker 和语义 costmap。
18. `autonomous_search_node.py` 等待运行时指令，默认通过 `/semantic_lio_fusion/qqbot_instruction` 获取。
19. 收到指令后，任务层可用 BTGen 生成行为树，也可回退到本地模糊指令规划。
20. 执行器查询 WorldModel 中的语义对象和 frontier，选择目标点。
21. 若选中语义对象，计算安全 standoff view goal；若没有可信对象，选择 frontier 探索点。
22. Nav2 `NavigateToPose` 执行导航。
23. 到达目标附近后使用 VLM 或文本 verifier 确认目标。
24. 成功则标记对象 verified；失败则拒绝当前候选并重新规划。
25. 任务结束后，根据配置可启动自动巡逻路线。

## 9. Nav2 与地图配置

Nav2 配置文件：

```text
src/semantic_lio_fusion/config/nav2/nav2_params.yaml
```

核心设置：

| 模块 | 配置 |
| --- | --- |
| 全局坐标系 | `world` |
| 机器人坐标系 | `smart_car/base_link` |
| Odom | `/smart_car/odom` |
| 全局静态层地图 | `/semantic_lio_fusion/lio_occupancy_grid` |
| 局部障碍输入 | `/smart_car/scan` |
| 全局障碍输入 | `/smart_car/scan` |
| 全局规划器 | `nav2_navfn_planner/NavfnPlanner` |
| 局部控制器 | `dwb_core::DWBLocalPlanner` |
| goal tolerance | `xy_goal_tolerance: 0.35`，`yaw_goal_tolerance: 0.35` |
| 机器人半径 | `0.32` |
| local costmap | 6m x 6m rolling window，分辨率 0.10m |
| global costmap | 使用 static layer、obstacle layer、inflation layer |

`lightweight_scan_mapper.py` 生成的地图常量：

| 常量 | 含义 |
| --- | --- |
| `UNKNOWN = -1` | 未知区域 |
| `FREE = 0` | 可通行区域 |
| `OCCUPIED = 100` | 障碍区域 |

默认地图参数来自主 launch：

| 参数 | 默认值 |
| --- | --- |
| `map_resolution` | `0.10` |
| `origin_x` | `-30.0` |
| `origin_y` | `-2.0` |
| `width` | `560` |
| `height` | `280` |
| `occupied_max_range` | `18.0` |
| `raytrace_max_range` | `12.0` |

## 10. 自主搜索配置

配置文件：

```text
src/semantic_lio_fusion/config/autonomous_search.yaml
```

关键配置：

| 配置 | 默认值/说明 |
| --- | --- |
| `goal` | 默认搜索 `printer` |
| `execute` | `true`，实际执行导航 |
| `wait_for_result` | `true` |
| `verify_after_object_navigation` | `true` |
| `reasoner.type` | `conceptgraph_native_vlm` |
| `verification.type` | `vlm` |
| `target_detection_interrupt.enabled` | `true`，在线检测到目标时可中断当前探索 |
| `search.frontier.*` | frontier 聚类、信息增益、风险和惩罚权重 |
| `search.semantic.standoff_m` | 语义目标观察距离，默认 `1.0m` |
| `conceptgraph_reasoning.expected_feature_dim` | `1024` |
| `conceptgraph_reasoning.prefer_clip_service` | `true`，优先使用 Grounded-SAM 服务的 `/clip_text` |
| `btgen_planner.enabled` | `true` |
| `btgen_planner.import_path` | `src/WMNavigation/ambiguous_bt_planner` |
| `primitive_executor.virtual_skill_mode` | `virtual_success` |
| `auto_patrol.enabled` | `true` |

自主搜索订阅/发布的主要话题：

| 类型 | 话题 |
| --- | --- |
| occupancy | `/semantic_lio_fusion/lio_occupancy_grid` |
| odom | `/smart_car/odom` |
| semantic objects | `/semantic_lio_fusion/semantic_objects` |
| online detections | `/semantic_lio_fusion/online_semantic_observer/detections` |
| QQBot instruction | `/semantic_lio_fusion/qqbot_instruction` |
| decision | `/semantic_lio_fusion/search_decision` |
| status | `/semantic_lio_fusion/search_status` |
| task plan | `/semantic_lio_fusion/task_plan` |
| search markers | `/semantic_lio_fusion/search_markers` |

## 11. 核心 Python 模块

### 11.1 `semantic_lio_fusion/domain.py`

定义 3D 语义地图和 SceneGraph 的核心数据模型，包括相机内参、keyframe、检测片段、对象节点、关系边和 LIO 轨迹。

### 11.2 `semantic_lio_fusion/geometry/transforms.py`

定义刚体变换 `Transform3D`：

```text
p_target = matrix @ p_source
```

它显式保存 `target_frame`、`source_frame`、4x4 齐次矩阵和时间戳，并支持 identity、translation+quaternion 构造、inverse、compose、apply、to_dict/from_dict。

### 11.3 `semantic_lio_fusion/store/scene_graph_store.py`

定义版本化 SceneGraph JSON 存储。目录结构：

```text
scene_graph_store_root/
├── active_version.txt
└── versions/
    └── <graph_id>_lioXXXX_semXXXX/
        ├── metadata.json
        ├── objects.json
        ├── relations.json
        ├── fragments.json
        └── keyframes.json
```

版本 id 格式：

```text
<graph_id>_lio%04d_sem%04d
```

### 11.4 `semantic_lio_fusion/navigation/`

| 文件 | 作用 |
| --- | --- |
| `world_model.py` | 机器人当前位姿、占据栅格、frontier、语义对象和搜索历史 |
| `frontier.py` | 从未知/自由边界提取 frontier，按信息增益、距离、风险、语义提示打分 |
| `semantic_map.py` | 将 WorldModel 中的语义对象转换成可导航候选目标 |
| `reasoner.py` | 规则、ConceptGraph、LLM/VLM reasoner，选择 object 或 frontier |
| `conceptgraph_reasoning.py` | 使用 CLIP 文本特征与对象特征计算语义匹配分数 |
| `ros_adapters.py` | ROS2 消息到 WorldModel 的桥接、Nav2 action adapter、图像 provider |
| `search_controller.py` | 对象/frontier 决策核心和在线搜索状态机 |
| `target_verifier.py` | Noop、文本 LLM、VLM 目标确认器 |
| `search_logging.py` | 搜索任务日志 |
| `llm_client.py` | OpenAI-compatible chat client |

### 11.5 `semantic_lio_fusion/perception/`

| 文件 | 作用 |
| --- | --- |
| `backends.py` | 2D detection 数据结构和感知后端接口 |
| `grounded_sam_service.py` | Grounded-SAM/CLIP HTTP 服务 |

HTTP 服务端点：

| Endpoint | 作用 |
| --- | --- |
| `/health` | 健康检查 |
| `/detect` | 对图像执行 Grounded-SAM 检测 |
| `/conceptgraph_detections` | 输出 ConceptGraph 可用检测结果 |
| `/clip_text` | 编码文本 CLIP feature |

### 11.6 `semantic_lio_fusion/semantics/`

| 文件 | 作用 |
| --- | --- |
| `conceptgraph_native.py` | native ConceptGraph 批处理运行器、检测预计算、场景图生成 |
| `conceptgraph_runner.py` | 原始 ConceptGraph 命令构造器 |
| `conceptgraph_importer.py` | 将 ConceptGraph 输出导入 SceneGraphStore |

### 11.7 `semantic_lio_fusion/datasets/`

`conceptgraph_record3d.py` 将在线 RGB-D keyframe 导出成 ConceptGraph/Record3D 风格数据集，供 native ConceptGraph 离线批处理。

### 11.8 `semantic_lio_fusion/planning/`

`semantic_costmap.py` 将 SceneGraph 中的 3D 对象 bbox 投影到 2D costmap/occupancy grid，用于语义对象在地图上的可视化和代价融合。

### 11.9 `semantic_lio_fusion/tasks/`

| 文件 | 作用 |
| --- | --- |
| `instruction_planner.py` | 本地模糊指令解析，生成 `InstructionPlan` |
| `btgen_adapter.py` | 调用 `ambiguous_bt_planner` 或 LLM 生成 BehaviorTree.CPP XML |
| `primitive_executor.py` | 执行行为树 primitive，绑定语义搜索、导航、验证、虚拟技能 |
| `executor.py` | 在旧式 SearchStateMachine 外层增加任务执行限制和状态记录 |

### 11.10 `src/WMNavigation/ambiguous_bt_planner/`

这是独立的模糊指令行为树规划器。它负责：

1. 将自然语言指令解析为 intent。
2. 规划 action sequence。
3. 生成 BehaviorTree.CPP XML。
4. 用 primitive catalog 校验行为树是否合法。
5. 可使用 OpenAI-compatible LLM，也可本地规则 fallback。

## 12. 核心数据结构

### 12.1 语义 3D 场景图数据结构

定义位置：

```text
src/semantic_lio_fusion/semantic_lio_fusion/domain.py
```

| 类型 | 字段 | 说明 |
| --- | --- | --- |
| `CameraIntrinsics` | `width`, `height`, `fx`, `fy`, `cx`, `cy`, `depth_scale` | RGB-D 相机内参 |
| `FrameQuality` | `depth_valid_ratio`, `blur_score`, `exposure_score`, `sync_dt_ms`, `accepted`, `reason` | keyframe 质量 |
| `FeatureRef` | `path`, `dim`, `model` | 特征文件引用，例如 CLIP feature |
| `ClassCandidate` | `name`, `confidence` | 类别候选 |
| `BBox3D` | `center[3]`, `size[3]`, `yaw` | 3D 包围盒，支持由点云生成 |
| `ObjectQuality` | `num_points`, `num_observations`, `mean_mask_confidence`, `association_confidence` | 对象质量统计 |
| `SemanticKeyframe` | `keyframe_id`, `stamp`, `camera_frame`, `rgb_path`, `depth_path`, `intrinsics`, `T_map_camera`, `source_lio_keyframe_id`, `quality` | 语义关键帧 |
| `ObjectFragment3D` | `fragment_id`, `semantic_keyframe_id`, `detection_id`, `points_camera_path`, `local_bbox_camera`, `mask_area`, `mask_confidence`, `clip_feature`, `class_candidates`, `caption_candidates`, `points_map_cache_path` | 单帧检测投影出的 3D 对象片段 |
| `ObjectNode` | `object_id`, `status`, `caption`, `centroid_map`, `bbox_map`, `pointcloud_map_path`, `fragment_ids`, `support_keyframe_ids`, `class_candidates`, `clip_feature`, `first_seen`, `last_seen`, `dynamic_score`, `quality` | 多帧融合后的语义对象 |
| `RelationEdge` | `subject_id`, `predicate`, `object_id`, `confidence`, `source`, `support_keyframe_ids`, `graph_version` | 场景图关系边 |
| `SceneGraphVersion` | `graph_id`, `lio_pose_graph_seq`, `semantic_update_seq`, `loop_corrected`, `created_at`, `object_count`, `relation_count` | SceneGraph 版本元数据 |
| `SceneGraph` | `version`, `objects`, `relations`, `fragments`, `keyframes` | 完整场景图 |
| `LioKeyframe` | `keyframe_id`, `stamp`, `T_map_lidar`, `cloud_path` | LIO 关键帧 |
| `LioTrajectory` | `keyframes` | LIO 轨迹 |

对象状态常见含义：

| `status` | 含义 |
| --- | --- |
| `active` | 可作为搜索/导航候选 |
| `rejected` | 已被验证失败或明确排除 |
| `verified` | 已被任务验证确认 |

### 12.2 导航世界模型数据结构

定义位置：

```text
src/semantic_lio_fusion/semantic_lio_fusion/navigation/world_model.py
```

| 类型 | 字段 | 说明 |
| --- | --- | --- |
| `Pose2D` | `x`, `y`, `yaw`, `timestamp`, `confidence` | 机器人 2D 位姿 |
| `NavigationGoal` | `x`, `y`, `yaw`, `frame_id`, `name` | 可发送给 Nav2 的目标 |
| `Frontier` | `id`, `cells`, `centroid_cell`, `centroid_world`, `information_gain`, `travel_cost`, `revisit_penalty`, `attempt_penalty`, `failed_penalty`, `risk_score`, `semantic_score`, `score`, `nearby_objects`, `semantic_reason`, `semantic_evidence` | 探索 frontier 候选 |
| `SemanticObject2D` | `id`, `label`, `position`, `confidence`, `caption`, `status`, `source`, `class_names`, `feature_path`, `feature_model`, `num_observations`, `bbox_center`, `bbox_extent`, `position_3d` | 2D 导航层语义对象 |
| `SearchHistory` | `attempted_goals`, `visited_goals`, `failed_goals`, `rejected_objects`, `last_decisions` | 搜索记忆和惩罚来源 |
| `WorldModel` | `pose`, `occupancy_grid`, `frontiers`, `semantic_objects`, `history`, 更新时间戳和地图参数 | 搜索/导航共享状态 |

`WorldModel` 的关键方法：

| 方法 | 作用 |
| --- | --- |
| `update_pose` | 更新机器人位姿 |
| `update_occupancy_grid` | 更新占据栅格、分辨率和 origin |
| `update_frontiers` | 更新 frontier 列表 |
| `add_semantic_object(s)` | 合并语义对象，过滤门类对象，按语义词和位置做近邻合并 |
| `mark_object_rejected` | 将对象加入 rejected 列表 |
| `mark_object_verified` | 将对象标记为 verified |
| `nearest_free_world` | 在目标附近搜索可通行点 |
| `world_to_grid` / `grid_to_world` | 世界坐标与栅格坐标转换 |
| `summary` | 输出世界模型摘要 |

### 12.3 搜索状态机数据结构

定义位置：

```text
src/semantic_lio_fusion/semantic_lio_fusion/navigation/search_controller.py
```

| 类型 | 字段/状态 | 说明 |
| --- | --- | --- |
| `SearchDecision` | `target_type`, `target_id`, `goal`, `score`, `reason`, `reasoner_metadata` | 一次搜索决策 |
| `SearchStage` | `INIT`, `WAIT_FOR_MAP`, `WAIT_FOR_KNOWN_SPACE`, `EXPLORE`, `NAVIGATE_TO_FRONTIER`, `NAVIGATE_TO_OBJECT`, `VERIFY_TARGET`, `SUCCESS`, `NAVIGATION_FAILED`, `VERIFY_FAILED`, `SEARCH_EXHAUSTED`, `ERROR` | 在线搜索阶段 |
| `SearchController` | `world`, `explorer`, `semantic_map`, `reasoner`, `adapter` | 选择 object/frontier 的核心 |
| `SearchStateMachine` | `controller`, `goal`, `verifier`, `image_provider`, `execute`, 导航/验证状态 | 执行在线搜索 loop |

`SearchController.choose_next()` 的逻辑：

1. 从 `SemanticMap` 找语义对象候选。
2. 从 `FrontierExplorer` 提取 frontier。
3. 调用 reasoner 在对象和 frontier 之间选择。
4. 若选对象，返回对象对应 view goal。
5. 若选 frontier，在 frontier 附近寻找可通行栅格并生成 `NavigationGoal`。

### 12.4 语义导航和验证数据结构

| 类型 | 位置 | 字段/作用 |
| --- | --- | --- |
| `ObjectCandidate` | `navigation/semantic_map.py` | 语义对象转导航候选，包含对象 id、label、goal、score、reason |
| `ReasonerChoice` | `navigation/reasoner.py` | reasoner 选择结果，包含 `target_type`、`target_id`、`reason`、`metadata` |
| `VerificationResult` | `navigation/target_verifier.py` | 验证是否找到目标，包含 found/confidence/reason 等 |
| `ConceptGraphFeatureScorer` | `navigation/conceptgraph_reasoning.py` | 将目标文本编码成 CLIP feature，与对象 feature 比较 |

### 12.5 感知与 ConceptGraph 数据结构

| 类型 | 位置 | 说明 |
| --- | --- | --- |
| `Detection2D` | `perception/backends.py` | 2D 检测结果，包含 label、confidence、bbox、caption、mask、source、metadata |
| `NativeConceptGraphConfig` | `semantics/conceptgraph_native.py` | native ConceptGraph 运行配置 |
| `NativeConceptGraphRunResult` | `semantics/conceptgraph_native.py` | 一次 native ConceptGraph 运行结果 |
| `NativeConceptGraphBatchRunner` | `semantics/conceptgraph_native.py` | 负责预计算检测、运行 mapping、生成 scenegraph |
| `ConceptGraphCommandBuilder` | `semantics/conceptgraph_runner.py` | 为原始 ConceptGraph 构造 shell 命令 |
| `ConceptGraphSceneMapImporter` | `semantics/conceptgraph_importer.py` | 导入 ConceptGraph 输出到 SceneGraphStore |
| `ConceptGraphRecord3DExporter` | `datasets/conceptgraph_record3d.py` | 导出 RGB-D keyframe 为 Record3D 数据集 |

### 12.6 任务规划和行为树数据结构

`semantic_lio_fusion/tasks/instruction_planner.py`：

| 类型 | 字段 |
| --- | --- |
| `InstructionPlan` | `instruction`, `task_type`, `target_category`, `ambiguity_level`, `execution_mode`, `behavior_tree_id`, `task_plan`, `fallback_policy`, `confidence`, `planner_backend`, `planner_reason` |

`semantic_lio_fusion/tasks/btgen_adapter.py`：

| 类型 | 字段 |
| --- | --- |
| `BTGenPlannerConfig` | `import_path`, `generator`, `max_tokens`, `temperature`, `include_runtime_context`, `allow_local_fallback` |
| `BTPlan` | `instruction`, `behavior_tree_xml`, `validation`, `planner_backend`, `raw_response`, `generated_at`, `runtime_context`, `fallback_reason`, `prompt` |

`semantic_lio_fusion/tasks/executor.py`：

| 类型 | 字段 |
| --- | --- |
| `TaskExecutionConfig` | `max_navigation_failures`, `max_verification_failures`, `max_total_ticks`, `max_runtime_sec` |
| `TaskExecutionStateMachine` | 包装搜索状态机，统计 tick、导航失败、验证失败和 node trace |

`semantic_lio_fusion/tasks/primitive_executor.py`：

| 类型 | 说明 |
| --- | --- |
| `PrimitiveExecutorConfig` | 行为树 primitive 执行参数 |
| `PrimitiveContext` | primitive 共享上下文，持有 world、controller、adapter、verifier、instruction 等 |
| `BehaviorTreeExecutor` | 解析并执行 BehaviorTree.CPP XML 中的 Sequence/Fallback/Retry/primitive |

`src/WMNavigation/ambiguous_bt_planner/ambiguous_bt_planner/models.py`：

| 类型 | 字段 |
| --- | --- |
| `Intent` | `raw_instruction`, `task_type`, `target_category`, `area_scope`, `ordering`, `target_count`, `inspection_required`, `ambiguity_level`, `confidence`, `missing_slots` |
| `ActionStep` | `step_id`, `action_type`, `description`, `params`, `fallback` |
| `BehaviorTreeNode` | `node_type`, `name`, `params`, `children` |
| `PlanResult` | `intent`, `action_sequence`, `behavior_tree`, `behavior_tree_xml`, `bt_generation_spec`, `validation`, `generation`, `notes` |

行为树 primitive catalog 允许的核心节点包括：

```text
WorldModelReady, HasSemanticCandidate, HasFrontier, GoalReachable,
ArrivedAtGoal, TargetVerified, ParseInstruction, QuerySemanticCandidates,
RankCandidates, SelectCandidate, ComputeViewGoal, MoveTo, InspectTarget,
ExtractFrontiers, ScoreFrontiers, SelectFrontier, UpdateWorldModel,
MarkRejected, SelectNextCandidate, AskClarification, ReportResult,
ReportFailure
```

同时保留一组虚拟/高层任务 primitive，用于处理消防、资源准备、通用任务执行、清理、升级人工等抽象行为。

## 13. 行为树与任务执行逻辑

收到指令后，`autonomous_search_node.py` 的任务执行大致分两条路径：

### 13.1 BTGen 路径

1. 从 QQBot 或 launch 参数获得 instruction。
2. `btgen_adapter.plan_with_btgen()` 构造 runtime context。
3. 若配置允许且 LLM client 可用，调用 OpenAI-compatible API 生成 BehaviorTree.CPP XML。
4. 用 `BehaviorTreeValidator` 检查 XML 是否只使用合法 primitive。
5. 如果 LLM 不可用或结果不可用，并且允许 fallback，使用本地 `AmbiguousInstructionPlanner` 生成行为树。
6. 将 `BTPlan` 发布到 `/semantic_lio_fusion/task_plan`。
7. `BehaviorTreeExecutor` 执行 XML。

### 13.2 本地任务状态机路径

1. `InstructionPlan` 解析模糊指令，得到 `target_category` 和任务类型。
2. `TaskExecutionStateMachine` 包装 `SearchStateMachine`。
3. 每个 tick 调用搜索状态机：
   - 等地图
   - 等已知空间或语义对象
   - 查询对象候选
   - 选择 frontier 或 object
   - 导航
   - 验证
   - 成功或失败重试
4. 超过导航失败、验证失败、tick 或时间预算后进入 `SEARCH_EXHAUSTED`。

## 14. 感知与 SceneGraph 数据流

在线语义感知链路：

```text
RGB-D + CameraInfo + Odom
        │
        ▼
online_semantic_observer.py
        │
        ├── 缓存 keyframe 到 conceptgraph_native_online/keyframes
        ├── 调用 Grounded-SAM /detect
        ├── 发布 online detections JSON
        ├── 将检测 mask + depth 投影成 3D fragment
        ├── 写入 SceneGraphStore
        └── 周期导出 Record3D 并异步运行 native ConceptGraph
```

SceneGraph 使用链路：

```text
SceneGraphStore active version
        │
        ▼
lightweight_scan_mapper.py
        │
        ├── 加载 ObjectNode
        ├── 投影 bbox 到 2D costmap
        ├── 发布 object markers
        └── 发布 semantic_objects JSON
                │
                ▼
autonomous_search_node.py / WorldModel
                │
                ├── SemanticMap 生成 object candidate
                ├── Reasoner 语义推理和打分
                └── Nav2 执行 view goal
```

## 15. Frontier 探索逻辑

`FrontierExplorer` 从 `WorldModel.occupancy_grid` 中查找自由空间和未知空间的边界，形成 frontier cluster。每个 frontier 的分数来自：

| 因子 | 作用 |
| --- | --- |
| `information_gain` | frontier 附近未知格子数量，越大越值得探索 |
| `travel_cost` | 到当前机器人位姿的距离，越远成本越高 |
| `revisit_penalty` | 访问过的位置惩罚 |
| `attempt_penalty` | 尝试过的位置惩罚 |
| `failed_penalty` | 导航失败过的位置惩罚 |
| `risk_score` | 靠近障碍的风险惩罚 |
| `semantic_score` | frontier 附近语义对象或目标相关性的奖励 |

当语义对象不可用、不可信或验证失败后，系统会转向 frontier 探索；探索后更新地图和语义对象，再重新决策。

## 16. Reasoner 类型

`navigation/reasoner.py` 提供多种选择策略：

| Reasoner | 作用 |
| --- | --- |
| `RuleBasedReasoner` | 规则方式优先选择对象，否则选择高分 frontier |
| `ConceptGraphSceneGraphPlanner` | 基于 SceneGraph 对象、类别、caption 和关系做选择 |
| `ConceptGraphNativeReasoner` | 使用 native ConceptGraph feature 做文本-对象匹配 |
| `ConceptGraphNativeVisualReasoner` | 结合 VLM，对对象/frontier 候选做视觉语义判断 |
| `LLMCandidateReasoner` | 让 LLM 根据候选摘要选择下一步 |
| `VisualCandidateReasoner` | 使用 VLM 结合图像上下文判断目标 |

默认配置为：

```yaml
reasoner:
  type: conceptgraph_native_vlm
```

## 17. OpenClaw/QQBot 指令桥接

OpenClaw 相关路径：

```text
openclaw/
openclaw/.openclaw/
```

启动时 `scripts/start_all.sh` 会：

1. 更新 OpenClaw 配置里的 workspace 路径。
2. 如 `openclaw/bin/start-gateway` 存在，后台启动 gateway。
3. 删除旧的 seen-state 文件，使 QQBot bridge 可识别新指令。

`openclaw_qqbot_instruction_bridge.py` 的逻辑：

1. 监听 OpenClaw session 目录。
2. 找到新的会话消息。
3. 将自然语言指令包装成 JSON。
4. 发布到 `/semantic_lio_fusion/qqbot_instruction`。

`autonomous_search_node.py` 默认 `wait_for_runtime_instruction=true`，因此启动后会等待 QQBot 或其它发布者在该话题上发来指令。

## 18. 自动巡逻路线

路线文件：

```text
workspaces/gazebo_office_validation/planning/office_patrol_route_nav2_executable.yaml
```

顶层字段：

| 字段 | 说明 |
| --- | --- |
| `route_id` | 路线 id |
| `frame_id` | 坐标系，当前为 `world` |
| `description` | 路线说明 |
| `start` | 起点名称 |
| `finish` | 终点名称 |
| `waypoints` | 巡逻点列表 |

每个 waypoint 的结构：

| 字段 | 说明 |
| --- | --- |
| `id` | waypoint id |
| `name` | 人类可读名称 |
| `type` | 区域/目标类型，例如 entrance、bathroom、cafe、cubicle、meeting_room |
| `pose.x/y/z/yaw` | 观察姿态 |
| `inspection.dwell_sec` | 停留检查时间 |
| `inspection.sensor_mode` | 检查传感器模式 |
| `inspection.notes` | 检查备注 |
| `navigation.desired_x/y` | Nav2 实际导航点 |
| `navigation.clearance_m` | 期望安全距离 |
| `navigation.connected_component` | 所属连通区域 |
| `navigation.snap_distance_m` | 从语义观察点到可导航点的偏移距离 |

## 19. 运行产物

启动后常见生成目录：

| 路径 | 内容 |
| --- | --- |
| `build_ros2/` | colcon build 目录 |
| `install_ros2/` | colcon install 目录 |
| `log_ros2/` | colcon 构建日志 |
| `runtime/logs/` | 总入口和 OpenClaw gateway 日志 |
| `runtime/cache/` | 运行缓存 |
| `remote-desktop/logs/` | dashboard/VNC 相关日志 |
| `workspaces/gazebo_office_validation/runtime_logs/` | Gazebo、语义观察器等运行日志 |
| `workspaces/gazebo_office_validation/autonomous_search_logs/latest/` | 自主搜索决策、状态、巡逻日志 |
| `workspaces/gazebo_office_validation/conceptgraph_native_online/` | 在线 keyframe、Record3D 导出、native ConceptGraph 运行结果 |
| `workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/` | SceneGraphStore 版本化语义地图 |
| `/tmp/semantic_lio_grounded_sam_requests` | Grounded-SAM 请求图像缓存 |
| `/tmp/semantic_lio_grounded_sam_masks` | Grounded-SAM mask 缓存 |

## 20. 修改和扩展入口

### 20.1 换 Gazebo 世界

修改：

```text
configs/runtime/runtime.env
```

主要变量：

```bash
WORLD_FILE=/path/to/world.world
GAZEBO_OFFICE_DATASET_ROOT=/path/to/dataset
```

### 20.2 换车辆模型

修改：

```bash
SMART_CAR_MODEL=/path/to/model.sdf
```

或调整：

```text
src/semantic_lio_fusion/tools/create_nonlight_smart_car_model.py
workspaces/gazebo_office_validation/nonlight_models/smart_car/model.sdf
```

### 20.3 修改地图大小和原点

修改：

```text
src/semantic_lio_fusion/launch/gazebo_semantic_search_runtime.launch.py
```

主要参数：

```text
map_resolution
origin_x
origin_y
width
height
occupied_max_range
raytrace_max_range
```

### 20.4 修改 Nav2 行为

修改：

```text
src/semantic_lio_fusion/config/nav2/nav2_params.yaml
```

常改项：

1. `xy_goal_tolerance`
2. `yaw_goal_tolerance`
3. `max_vel_x`
4. `max_vel_theta`
5. costmap inflation 半径
6. planner 是否允许 unknown

### 20.5 修改搜索目标和推理策略

修改：

```text
src/semantic_lio_fusion/config/autonomous_search.yaml
```

常改项：

```yaml
goal: printer
reasoner:
  type: conceptgraph_native_vlm
verification:
  type: vlm
search:
  semantic:
    standoff_m: 1.0
```

也可在 launch 参数里覆盖 `goal`、`instruction`、`reasoner_type`、`verification_type`。

### 20.6 修改在线语义类别

修改主 launch 中的：

```text
online_semantic_observer_classes
```

当前默认类别：

```text
chair, table, desk, cabinet, refrigerator, microwave, coffee_maker,
whiteboard, monitor, plant, sink, printer, trash_can, sofa
```

### 20.7 修改巡逻路线

修改：

```text
workspaces/gazebo_office_validation/planning/office_patrol_route_nav2_executable.yaml
```

要保证每个 waypoint 至少包含：

```yaml
id:
name:
type:
pose:
  x:
  y:
  z:
  yaw:
inspection:
  dwell_sec:
  sensor_mode:
  notes:
navigation:
  desired_x:
  desired_y:
  clearance_m:
```

### 20.8 新增行为树 primitive

需要同时修改：

1. `src/WMNavigation/ambiguous_bt_planner/ambiguous_bt_planner/primitives.py`
2. `src/semantic_lio_fusion/semantic_lio_fusion/tasks/primitive_executor.py`

第一处让规划器知道这个 primitive 合法，第二处让运行时真正能执行这个 primitive。

## 21. 最小运行闭环

当前项目的最小运行闭环可以概括为：

```text
start_all.sh
  -> run_mapping_semantic_planning_demo.sh
    -> colcon build semantic_lio_fusion
    -> Gazebo service.world + smart_car
    -> Gazebo pose/cmd_vel/scan bridge
    -> Grounded-SAM HTTP service
    -> ros2 launch gazebo_semantic_search_runtime.launch.py
      -> static TF
      -> lightweight_scan_mapper
      -> Nav2
      -> autonomous_search_node
      -> openclaw_qqbot_instruction_bridge
      -> online_semantic_observer
    -> dashboards
```

核心数据闭环：

```text
Gazebo sensors
  -> ROS2 topics
  -> lightweight_scan_mapper
  -> occupancy grid
  -> Nav2 + WorldModel

RGB-D/Odom
  -> online_semantic_observer
  -> Grounded-SAM/ConceptGraph
  -> SceneGraphStore
  -> semantic objects
  -> WorldModel

QQBot/runtime instruction
  -> autonomous_search_node
  -> BTGen/SearchController/Reasoner
  -> Nav2 NavigateToPose
  -> verifier
  -> success/replan/patrol
```

## 22. 维护注意事项

1. 项目启动依赖 ROS2 Humble、Gazebo、Nav2、Python 包、micromamba ConceptGraph 环境和模型权重。
2. `deps/conceptgraph/env_vars.semantic_lio.bash` 可能包含模型服务和密钥配置，修改文档或日志时不要展开其中敏感内容。
3. 当前 `install_ros2` 不存在，因此第一次启动会先构建；如果构建失败，优先查看 `log_ros2/`。
4. 语义感知链路依赖 GPU 模型加载，Grounded-SAM 首次启动可能耗时较长。
5. `AUTONOMOUS_SEARCH_WAIT_FOR_RUNTIME_INSTRUCTION=true` 时，系统启动后不会立刻搜索默认目标，而是等待 `/semantic_lio_fusion/qqbot_instruction` 或其它运行时指令。
6. 如果只想测试导航链路，可先关闭在线语义观察器和自主搜索，只保留 Gazebo、位姿桥、scan mapper 和 Nav2。
7. 如果只想测试语义链路，可保留 online semantic observer、Grounded-SAM 和 SceneGraphStore，暂时不执行 Nav2 goal。
