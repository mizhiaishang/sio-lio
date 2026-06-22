# Topic 和接口边界

本文档列出当前系统最重要的 ROS topic 和文件接口。

## 指令接口

| 接口 | 类型 | 方向 |
|---|---|---|
| `/semantic_lio_fusion/qqbot_instruction` | `std_msgs/String` | QQBot -> autonomous_search |
| `/semantic_lio_fusion/task_plan` | `std_msgs/String` JSON | autonomous_search -> dashboard |
| `/semantic_lio_fusion/search_status` | `std_msgs/String` JSON | autonomous_search -> dashboard/调试 |
| `/semantic_lio_fusion/search_decision` | `std_msgs/String` JSON | autonomous_search -> dashboard/日志 |

## 地图和导航接口

| 接口 | 类型 | 方向 |
|---|---|---|
| `/smart_car/scan` | `sensor_msgs/LaserScan` | Gazebo -> scan converter/mapper |
| `/smart_car/lidar_8line/points` | `sensor_msgs/PointCloud2` | scan converter -> 可视化/兼容点云 |
| `/semantic_lio_fusion/lio_occupancy_grid` | `nav_msgs/OccupancyGrid` | lightweight mapper -> move_base/search/dashboard |
| `/move_base/current_goal` | `geometry_msgs/PoseStamped` | move_base -> dashboard |
| `/move_base/NavfnROS/plan` | `nav_msgs/Path` | move_base -> dashboard |
| `/move_base/TebLocalPlannerROS/local_plan` | `nav_msgs/Path` | TEB -> dashboard |

## 语义接口

| 接口 | 类型 | 方向 |
|---|---|---|
| `/smart_car/depth_camera/rgb/image_raw` | `sensor_msgs/Image` | Gazebo -> semantic observer/dashboard |
| `/smart_car/depth_camera/depth/image_raw` | `sensor_msgs/Image` | Gazebo -> semantic observer |
| `/semantic_lio_fusion/online_semantic_observer/status` | `std_msgs/String` JSON | semantic observer -> dashboard |
| `/semantic_lio_fusion/online_semantic_observer/detections` | `std_msgs/String` JSON | semantic observer -> autonomous_search/dashboard |
| `/semantic_lio_fusion/semantic_objects` | `std_msgs/String` JSON | semantic observer/store -> search |
| `/semantic_lio_fusion/object_markers` | `visualization_msgs/MarkerArray` | semantic observer -> dashboard/search |

## 巡检接口

| 接口 | 类型 | 方向 |
|---|---|---|
| `/semantic_map/patrol_execution_status` | `std_msgs/String` | patrol executor -> dashboard |
| `/semantic_map/active_patrol_goal` | `visualization_msgs/MarkerArray` | patrol executor -> dashboard |

## 文件接口

| 文件/目录 | 作用 |
|---|---|
| `configs/runtime/runtime.env` | 工作树级运行环境 |
| `src/semantic_lio_fusion/config/autonomous_search.yaml` | 搜索和任务配置 |
| `workspaces/gazebo_office_validation/planning/office_patrol_route_move_base_executable.yaml` | 巡检路线 |
| `workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/active_version.txt` | 当前 SceneGraph active version |
| `workspaces/gazebo_office_validation/runtime_logs/online_semantic_observer/*.jsonl` | 语义观察日志 |
| `workspaces/gazebo_office_validation/autonomous_search_logs/latest/search_events.jsonl` | 搜索事件日志 |

## 接口修改原则

- 新增 topic 时同步更新 dashboard、日志和本文档。
- 修改 JSON 字段时同步检查 5903、5904 和 `search_events.jsonl` 消费逻辑。
- 不要让等待指令状态发布 move_base goal。
- 目标完成事件必须同时能被 search status、task plan 和 patrol executor 观察到。
