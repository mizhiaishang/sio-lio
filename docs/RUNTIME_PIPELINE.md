# 完整运行链路

本文档从数据流角度说明系统启动后每个模块做什么。

## 启动阶段

`scripts/restart_all.sh` 会先调用停止逻辑，再通过 `scripts/start_all.sh` 启动完整栈。主入口最终进入：

```text
src/semantic_lio_fusion/tools/run_mapping_semantic_planning_demo.sh
```

启动内容包括：

1. `roscore`
2. Gazebo `service.world`
3. smart_car 模型
4. Gazebo 位姿到 odom 的桥接
5. `/smart_car/scan` 到 8 线 2D 点云转换
6. 轻量栅格建图
7. move_base + TEB
8. Grounded-SAM 常驻服务
9. ConceptGraph 在线语义观察器
10. autonomous search node
11. OpenClaw QQBot 指令桥
12. 5903/5904 dashboard

## 指令进入前

系统应处于等待指令状态：

```text
/semantic_lio_fusion/search_status.stage = WAIT_FOR_INSTRUCTION
```

此时不应该主动发布新的全局目标，也不应该启动巡检路线。感知、建图、VNC 和 QQBot 可以正常运行。

## QQ 指令入口

OpenClaw/QQBot 接到用户消息后，由：

```text
ros/scripts/openclaw_qqbot_instruction_bridge.py
```

转发到：

```text
/semantic_lio_fusion/qqbot_instruction
```

`autonomous_search_node.py` 收到后，调用任务规划链路解析自然语言。

## 任务规划链路

任务规划由 `semantic_lio_fusion/tasks/` 负责：

1. `instruction_planner.py` 解析自然语言意图和目标类别。
2. `btgen_adapter.py` 尝试生成或适配行为树。
3. `executor.py` 驱动行为树状态机。
4. `primitive_executor.py` 将行为树节点转换为搜索、导航、验证、巡检动作。

当前目标是支持任意模糊指令，例如：

```text
我想找一个冰箱
```

系统需要判断目标类别、查询语义图、决定是否导航到已有对象或继续探索。

## 世界模型

`semantic_lio_fusion/navigation/world_model.py` 维护搜索决策所需的共享状态：

- 当前机器人位姿；
- 在线栅格地图；
- 当前 frontier；
- 历史已尝试、已访问、失败目标；
- 历史语义对象；
- 搜索阶段；
- 已验证/已拒绝对象状态。

顶层模型和搜索控制器不应只依赖当前 RGB 帧，而应基于世界模型中的历史语义对象和 SceneGraph 结果做决策。

## 感知与语义

语义链路由两个部分组成：

1. `perception/grounded_sam_service.py`
   - 常驻 GPU；
   - 提供 Grounded-SAM 检测和分割服务；
   - 检测框置信度默认 0.50。

2. `ros/scripts/online_semantic_observer.py`
   - 订阅 RGB-D、camera info、odom；
   - 从实时帧生成检测和 3D 观测；
   - 写入 SceneGraphStore；
   - 周期性调用 ConceptGraph native pipeline 更新语义对象和关系。

## 搜索与探索

搜索链路由 `semantic_lio_fusion/navigation/` 负责：

| 模块 | 作用 |
|---|---|
| `frontier.py` | 从栅格地图提取候选 frontier 并打分 |
| `semantic_map.py` | 从世界模型语义对象中找目标候选 |
| `reasoner.py` | 融合规则、LLM、VLM、ConceptGraph 得出下一步 |
| `search_controller.py` | 选择 object 或 frontier，并发布导航目标 |
| `target_verifier.py` | 目标到达后确认是否完成任务 |
| `ros_adapters.py` | ROS topic、move_base、image provider 适配 |

执行逻辑：

1. 若语义图已有目标候选，优先导航到候选对象。
2. 若没有目标候选，提取 frontier 并按信息增益、距离、失败惩罚、语义相关性打分。
3. 导航失败会记录失败点，后续降低同一区域优先级。
4. 识别到明确目标时中断探索，进入验证和下一步决策。

## 自动巡检

任务确认完成后，`autonomous_search_node.py` 会触发巡检：

```text
ros/scripts/execute_patrol_route.py
```

巡检路线来自：

```text
workspaces/gazebo_office_validation/planning/office_patrol_route_move_base_executable.yaml
```

关键原则：

- 巡检路线应基于已探索地图内的可通行区域；
- 不应在未知区域中直接硬塞完整巡检目标；
- 巡检状态发布到 `/semantic_map/patrol_execution_status`。

## 可视化

| VNC | 内容 |
|---|---|
| 5903 | 主流程：RGB、栅格、在线语义图、导航/巡检可视化 |
| 5904 | 任务推理、行为树节点、模型反馈、frontier 选择原因 |

5903 和 5904 由 `remote-desktop/` 和两个 dashboard 脚本共同提供。
