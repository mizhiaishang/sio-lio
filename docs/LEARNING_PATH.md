# 学习路径

## 第 1 天：跑通系统

目标：知道系统怎么启动、怎么看状态。

阅读：

1. `README.md`
2. `docs/OPERATIONS.md`
3. `configs/runtime/runtime.env`

操作：

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
bash scripts/verify_runtime.sh
```

观察：

- VNC 5903；
- VNC 5904；
- `/semantic_lio_fusion/search_status`；
- `/semantic_lio_fusion/task_plan`。

## 第 2 天：理解主流程

目标：知道从 QQ 指令到巡检的链路。

阅读：

1. `docs/RUNTIME_PIPELINE.md`
2. `ros/scripts/autonomous_search_node.py`
3. `tasks/instruction_planner.py`
4. `tasks/executor.py`
5. `tasks/primitive_executor.py`

重点问题：

- 指令在哪里进入 ROS？
- 指令如何变成任务目标？
- 什么时候开始导航？
- 什么时候确认任务完成？
- 什么时候自动巡检？

## 第 3 天：理解搜索和世界模型

目标：知道系统为什么选择某个目标或 frontier。

阅读：

1. `navigation/world_model.py`
2. `navigation/search_controller.py`
3. `navigation/frontier.py`
4. `navigation/semantic_map.py`
5. `navigation/reasoner.py`

重点问题：

- 世界模型保存了哪些历史信息？
- 语义对象如何参与搜索？
- frontier 的分数由哪些因素构成？
- 导航失败后如何避免重复选同一点？

## 第 4 天：理解在线语义

目标：知道检测框、语义对象和 SceneGraph 怎么产生。

阅读：

1. `ros/scripts/online_semantic_observer.py`
2. `perception/grounded_sam_service.py`
3. `perception/backends.py`
4. `semantics/conceptgraph_native.py`
5. `store/scene_graph_store.py`

重点问题：

- Grounded-SAM 服务如何被调用？
- RGB-D 如何变成 3D 语义对象？
- ConceptGraph native 什么时候运行？
- SceneGraph 结果在哪里保存？

## 第 5 天：理解可视化和展示

目标：能改 5903 和 5904 展示。

阅读：

1. `ros/scripts/mapping_semantic_planning_dashboard.py`
2. `ros/scripts/bt_llm_feedback_dashboard.py`
3. `remote-desktop/`

重点问题：

- 5903 每个面板订阅哪些 topic？
- 5904 如何展示任务推理？
- 等待指令状态如何避免显示历史路径？
- 巡检状态如何覆盖搜索状态？

## 第 6 天：改一个小功能

建议任务：

1. 调整 frontier 展示样式；
2. 调整 5904 模型反馈措辞；
3. 增加一个新的语义类别；
4. 修改巡检路线；
5. 增加搜索日志字段。

改动后执行：

```bash
python3 -m compileall -q src/semantic_lio_fusion/semantic_lio_fusion src/semantic_lio_fusion/ros/scripts
bash scripts/verify_runtime.sh
```

## 学习原则

- 先看运行链路，再看局部算法。
- 先看 ROS 节点入口，再看 Python 包内部实现。
- 不要从 `deps/` 开始读；那是第三方依赖。
- 修改前先确认数据从哪个 topic 来、输出到哪个 topic。
- 任何涉及目标完成和巡检切换的改动，都要同时看 `autonomous_search_node.py`、`primitive_executor.py` 和 `execute_patrol_route.py`。
