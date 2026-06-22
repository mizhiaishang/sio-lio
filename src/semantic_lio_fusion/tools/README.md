# tools

这里保存不属于 Python 包的辅助工具。

| 文件 | 职责 |
|---|---|
| `gazebo_model_state_pose_bridge.py` | Gazebo model state 到 odom/TF 的桥接 |
| `run_mapping_semantic_planning_demo.sh` | 完整 demo 主启动脚本 |

主启动链：

```text
scripts/start_all.sh
  -> src/semantic_lio_fusion/tools/run_mapping_semantic_planning_demo.sh
```

日常修改应尽量保持这个入口稳定。
