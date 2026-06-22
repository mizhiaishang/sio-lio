# 源码模块说明

本文档用于学习和修改源码时快速定位。

## ROS 节点入口

| 文件 | 节点/作用 |
|---|---|
| `ros/scripts/autonomous_search_node.py` | 总控制节点：等待 QQ 指令、任务规划、搜索、验证、自动巡检 |
| `ros/scripts/online_semantic_observer.py` | 在线 RGB-D 语义观察器，写入 ConceptGraph/SceneGraph |
| `ros/scripts/lightweight_scan_mapper.py` | 轻量 LaserScan 栅格建图 |
| `ros/scripts/scan_to_8line_cloud.py` | 将 2D scan 转成 8 线 2D 点云格式 |
| `ros/scripts/openclaw_qqbot_instruction_bridge.py` | OpenClaw 会话到 ROS 指令 topic 的桥 |
| `ros/scripts/execute_patrol_route.py` | 巡检路线执行器 |
| `ros/scripts/mapping_semantic_planning_dashboard.py` | 5903 主 dashboard |
| `ros/scripts/bt_llm_feedback_dashboard.py` | 5904 任务推理 dashboard |

## Launch 和配置

| 文件 | 作用 |
|---|---|
| `launch/gazebo_semantic_search_runtime.launch` | 完整运行时主 launch |
| `launch/autonomous_search.launch` | 搜索控制节点 launch |
| `launch/pointcloud_bev_move_base.launch` | 栅格地图 + move_base 导航 launch |
| `config/autonomous_search.yaml` | 搜索、验证、reasoner、BTGen、自动巡检配置 |
| `config/pointcloud_bev_move_base/*.yaml` | move_base、costmap、TEB 配置 |

## 任务层

路径：

```text
semantic_lio_fusion/tasks/
```

| 文件 | 作用 |
|---|---|
| `instruction_planner.py` | 自然语言指令到结构化任务 |
| `btgen_adapter.py` | BTGen/LLM 行为树规划适配 |
| `executor.py` | 行为树执行状态机 |
| `primitive_executor.py` | 具体动作原语执行，如搜索目标、验证、巡检 |

学习重点：

1. 如何把“我想找一个冰箱”解析为目标类别。
2. 如何决定当前任务是否需要返回、是否要巡检、是否要继续搜索。
3. 目标发现后如何中断当前探索并等待/执行下一步决策。

## 导航和世界模型层

路径：

```text
semantic_lio_fusion/navigation/
```

| 文件 | 作用 |
|---|---|
| `world_model.py` | 统一维护地图、位姿、语义对象、历史决策 |
| `search_controller.py` | object/frontier 选择和状态机 |
| `frontier.py` | frontier 提取和评分 |
| `semantic_map.py` | 基于语义对象生成目标候选 |
| `reasoner.py` | 规则、LLM、VLM、ConceptGraph reasoner |
| `conceptgraph_reasoning.py` | ConceptGraph 特征/语义打分 |
| `target_verifier.py` | 到达目标后的确认逻辑 |
| `ros_adapters.py` | ROS topic、move_base、图像数据适配 |
| `search_logging.py` | 搜索事件日志 |

学习重点：

1. `WorldModel` 是运行期事实来源。
2. `SearchController.choose_next()` 决定下一步去对象还是去 frontier。
3. frontier 不是目标本身，而是“下一块值得探索的未知边界”。
4. 目标确认完成后才允许触发巡检。

## 感知和语义层

路径：

```text
semantic_lio_fusion/perception/
semantic_lio_fusion/semantics/
semantic_lio_fusion/store/
```

| 文件 | 作用 |
|---|---|
| `perception/grounded_sam_service.py` | Grounded-SAM HTTP 服务，常驻 GPU |
| `perception/backends.py` | 检测结果结构、服务客户端、标签规范化 |
| `semantics/conceptgraph_native.py` | ConceptGraph native batch pipeline 调用 |
| `semantics/conceptgraph_importer.py` | ConceptGraph 输出转项目内 SceneGraph |
| `semantics/conceptgraph_runner.py` | ConceptGraph 运行封装 |
| `store/scene_graph_store.py` | SceneGraph 文件读写、active version |

学习重点：

1. 直接检测框不是最终语义图，最终应该进入 SceneGraphStore 和 WorldModel。
2. Grounded-SAM 服务负责检测/分割；ConceptGraph 负责对象融合和关系图。
3. 历史语义必须保留，不能只看当前帧。

## Dashboard 层

| 文件 | 作用 |
|---|---|
| `mapping_semantic_planning_dashboard.py` | 5903 主视图 |
| `bt_llm_feedback_dashboard.py` | 5904 推理/任务视图 |

修改 dashboard 时注意：

- 5903 重点展示运行结果，不堆文字；
- 5904 重点展示“当前情况、要做什么、为什么这样做、下一步怎么做”；
- 不要让初始等待指令状态显示历史全局规划线；
- 目标检测、任务确认和巡检切换状态要同步更新。

## 推荐阅读路径

1. `ros/scripts/autonomous_search_node.py`
2. `tasks/instruction_planner.py`
3. `tasks/executor.py`
4. `tasks/primitive_executor.py`
5. `navigation/world_model.py`
6. `navigation/search_controller.py`
7. `navigation/reasoner.py`
8. `ros/scripts/online_semantic_observer.py`
9. `semantics/conceptgraph_native.py`
10. 两个 dashboard 脚本
