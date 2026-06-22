# planning

这里保存语义规划辅助逻辑。

| 文件 | 职责 |
|---|---|
| `semantic_costmap.py` | 语义对象到 costmap/代价表达相关逻辑 |

当前主导航路径由轻量栅格地图和 move_base/TEB 执行。这里不负责完整全局规划器实现。
