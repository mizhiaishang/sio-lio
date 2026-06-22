# ros

这里保存 ROS 节点脚本入口。

主要脚本在 `scripts/`：

| 脚本 | 职责 |
|---|---|
| `autonomous_search_node.py` | 总控制节点 |
| `online_semantic_observer.py` | 在线语义观察器 |
| `lightweight_scan_mapper.py` | 轻量栅格建图 |
| `scan_to_8line_cloud.py` | 8 线 2D 点云转换 |
| `openclaw_qqbot_instruction_bridge.py` | QQBot 指令桥 |
| `execute_patrol_route.py` | 巡检执行 |
| `mapping_semantic_planning_dashboard.py` | 5903 主可视化 |
| `bt_llm_feedback_dashboard.py` | 5904 任务推理可视化 |

业务逻辑不要堆在这里；节点脚本应主要负责 ROS 参数、topic、service/action 适配。可复用逻辑放到 `semantic_lio_fusion/` Python 包内。
