# navigation

这里是搜索、世界模型和导航决策核心。

| 文件 | 职责 |
|---|---|
| `world_model.py` | 地图、位姿、语义对象、frontier、历史状态的统一事实来源 |
| `frontier.py` | 从栅格地图提取 frontier 并评分 |
| `semantic_map.py` | 根据语义对象生成目标候选 |
| `search_controller.py` | 在目标对象和 frontier 之间做下一步决策 |
| `reasoner.py` | 规则、LLM、VLM、ConceptGraph reasoner |
| `conceptgraph_reasoning.py` | ConceptGraph 特征和语义打分 |
| `target_verifier.py` | 导航到目标后的任务完成确认 |
| `ros_adapters.py` | ROS topic、move_base、图像适配 |
| `search_logging.py` | 搜索事件日志 |

修改重点：

- 与“为什么选择这个 frontier/目标”有关，优先看 `reasoner.py` 和 `frontier.py`。
- 与“是否已经找到目标”有关，优先看 `semantic_map.py`、`target_verifier.py` 和 `world_model.py`。
- 与“导航目标如何发给 move_base”有关，优先看 `ros_adapters.py`。
