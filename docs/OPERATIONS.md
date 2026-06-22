# 运行、测试和排障

## 常用命令

启动完整系统：

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
```

后台启动：

```bash
cd /path/to/sio-lio
WORKTREE_ROOT=/path/to/sio-lio bash scripts/start_detached.sh
```

停止完整系统：

```bash
cd /path/to/sio-lio
bash scripts/stop_all.sh --include-openclaw
```

验证当前状态：

```bash
cd /path/to/sio-lio
bash scripts/verify_runtime.sh
```

## VNC

| 端口 | 内容 |
|---|---|
| `localhost:5903` | 主流程 dashboard |
| `localhost:5904` | 行为树和模型反馈 dashboard |

VNC 密码文件：

```text
configs/vnc/vnc-password.txt
```

## 关键 ROS topic

| Topic | 作用 |
|---|---|
| `/semantic_lio_fusion/qqbot_instruction` | QQBot 转入的自然语言指令 |
| `/semantic_lio_fusion/search_status` | 搜索状态 |
| `/semantic_lio_fusion/task_plan` | 任务规划和行为树信息 |
| `/semantic_lio_fusion/search_decision` | 当前搜索决策 |
| `/semantic_lio_fusion/search_markers` | frontier、目标、路径等 marker |
| `/semantic_lio_fusion/lio_occupancy_grid` | 轻量在线栅格地图 |
| `/semantic_lio_fusion/semantic_objects` | 当前语义对象 |
| `/semantic_lio_fusion/online_semantic_observer/status` | 语义观察器状态 |
| `/semantic_lio_fusion/online_semantic_observer/detections` | 实时检测结果 |
| `/move_base/current_goal` | 当前 move_base 目标 |
| `/semantic_map/patrol_execution_status` | 巡检执行状态 |

## 日志位置

| 路径 | 内容 |
|---|---|
| `runtime/logs/` | 顶层 detached/start/openclaw 日志 |
| `workspaces/gazebo_office_validation/runtime_logs/mapping_semantic_planning_demo/demo.log` | 主 demo 启动日志 |
| `workspaces/gazebo_office_validation/runtime_logs/online_semantic_observer/events.jsonl` | 在线语义事件 |
| `workspaces/gazebo_office_validation/runtime_logs/online_semantic_observer/detections.jsonl` | 检测结果 |
| `workspaces/gazebo_office_validation/autonomous_search_logs/latest/search_events.jsonl` | 搜索和任务事件 |
| `openclaw/.openclaw/logs/gateway.stdout.log` | OpenClaw gateway 日志 |
| `/root/.ros/log/` | ROS 节点日志 |

## 指令测试

如果 QQBot 已连接，直接在 QQ 发：

```text
我想找一个冰箱
```

ROS 内部快速模拟指令：

```bash
source /opt/ros/noetic/setup.bash
rostopic pub -1 /semantic_lio_fusion/qqbot_instruction std_msgs/String "data: '我想找一个冰箱'"
```

## 期望状态

无指令时：

- `search_status.stage` 应为 `WAIT_FOR_INSTRUCTION`；
- 不应出现新的全局规划目标；
- 感知、建图、OpenClaw 和 VNC 可以正常运行。

收到指令后：

- `/semantic_lio_fusion/task_plan` 更新；
- 5904 展示当前情况、任务分解、选择理由和模型反馈；
- 若语义图已有目标，则导航到目标；
- 若没有目标，则选择 frontier 探索；
- 识别到目标后中断探索并进行确认；
- 任务确认完成后自动启动巡检。

## 常见问题

### QQ 指令没有进入 ROS

检查：

```bash
cd /path/to/sio-lio/openclaw
./bin/openclaw channels status --probe
tail -n 100 .openclaw/logs/gateway.stdout.log
rostopic echo /semantic_lio_fusion/qqbot_instruction
```

### VNC 连不上

检查端口：

```bash
ss -ltnp | rg '(:5903|:5904)'
```

检查日志：

```bash
tail -n 80 remote-desktop/logs/x11vnc-5903.log
tail -n 80 remote-desktop/logs/x11vnc-5904.log
tail -n 80 remote-desktop/logs/xvfb-3.log
tail -n 80 remote-desktop/logs/xvfb-4.log
```

### 目标识别后没有巡检

检查：

```bash
rostopic echo /semantic_lio_fusion/search_status
rostopic echo /semantic_map/patrol_execution_status
tail -n 120 workspaces/gazebo_office_validation/autonomous_search_logs/latest/search_events.jsonl
```

重点确认：

- 目标验证是否成功；
- `auto_patrol_enabled` 是否为 true；
- 巡检路线文件是否存在；
- move_base action server 是否可用。

### 语义图只显示当前帧

检查：

```bash
tail -n 100 workspaces/gazebo_office_validation/runtime_logs/online_semantic_observer/events.jsonl
cat workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/active_version.txt
```

如果 SceneGraphStore 没有更新，优先查 `online_semantic_observer.py` 和 Grounded-SAM 服务日志。
