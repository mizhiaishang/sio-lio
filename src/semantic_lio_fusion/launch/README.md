# launch

这里保存 ROS launch 编排文件。

| 文件 | 职责 |
|---|---|
| `gazebo_semantic_search_runtime.launch` | 完整仿真、建图、导航、语义、搜索、QQ 桥主入口 |
| `autonomous_search.launch` | 单独启动语义搜索控制节点 |
| `pointcloud_bev_move_base.launch` | 轻量栅格地图和 move_base 导航 |

修改原则：

- 新增运行模块先确认是否必须加入完整闭环；
- 默认参数应保持“无 QQ 指令时等待”；
- 不要恢复已裁剪的 LIO-SAM/旧点云建图/旧 YOLO 分支。
