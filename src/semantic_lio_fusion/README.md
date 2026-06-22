# semantic_lio_fusion ROS Package

这是当前项目的核心业务源码。

## 目录

| 路径 | 作用 |
|---|---|
| `launch/` | ROS launch 编排 |
| `config/` | 搜索、move_base、costmap、TEB 配置 |
| `ros/scripts/` | ROS 节点入口脚本 |
| `semantic_lio_fusion/` | Python 业务包 |
| `tools/` | Gazebo/ROS 辅助工具 |

## 主要入口

| 文件 | 作用 |
|---|---|
| `ros/scripts/autonomous_search_node.py` | 总控制：QQ 指令、任务规划、搜索、验证、自动巡检 |
| `ros/scripts/online_semantic_observer.py` | 在线语义观察和 ConceptGraph 更新 |
| `ros/scripts/lightweight_scan_mapper.py` | 轻量栅格建图 |
| `ros/scripts/mapping_semantic_planning_dashboard.py` | 5903 dashboard |
| `ros/scripts/bt_llm_feedback_dashboard.py` | 5904 dashboard |

详细源码学习顺序见：

```text
../../docs/SOURCE_MODULES.md
../../docs/LEARNING_PATH.md
```
