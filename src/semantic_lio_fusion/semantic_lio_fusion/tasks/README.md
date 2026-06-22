# tasks

这里是模糊指令到行为树任务执行的任务层。

| 文件 | 职责 |
|---|---|
| `instruction_planner.py` | 自然语言指令解析为任务类型、目标类别和执行模式 |
| `btgen_adapter.py` | 调用或适配 LLM/BTGen 生成行为树 |
| `executor.py` | 行为树执行状态机 |
| `primitive_executor.py` | 搜索、导航、验证、巡检等动作原语 |

修改重点：

- 想支持新的模糊指令类型：改 `instruction_planner.py`。
- 想改变任务分解展示和执行顺序：看 `btgen_adapter.py` 与 `executor.py`。
- 想改变“目标找到后是否巡检”：看 `primitive_executor.py` 和 `autonomous_search_node.py` 中的自动巡检触发。
