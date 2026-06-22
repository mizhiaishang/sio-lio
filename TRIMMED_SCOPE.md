# 裁剪范围说明

## 保留目标

本工作树只保留当前项目演示和继续开发需要的最小完整链路：

- Gazebo office 仿真；
- smart_car 运动学模型；
- 8 线 2D 点云转换；
- 在线轻量栅格建图；
- move_base 导航；
- ConceptGraph 在线语义；
- Grounded-SAM 检测服务入口；
- 模糊 QQ 指令入口；
- 行为树 / 顶层模型反馈；
- 5903 / 5904 可视化；
- 搜索完成后自动巡检。

## 已排除内容

以下内容已从当前业务工作树中排除：

- 大量历史 `runtime_logs`；
- 历史截图；
- 调试 `.pid` / `.log`；
- Python `__pycache__` / `.pyc`；
- 旧 LIO-SAM / pointcloud_to_grid 路线；
- 旧 YOLO 分割后端；
- 旧 Gazebo 语义先验导入；
- 静态 map_server 分支与静态地图；
- DWA 配置；
- 旧 Gazebo web teleop / RViz / noVNC 演示资产；
- OpenClaw 私密会话、device auth、memory、task 数据库。

## 外部安装依赖

工作树内已经包含当前项目需要直接引用的源码、配置、Gazebo world、OpenClaw 桥接目录和模型依赖目录。宿主机仍需要预装 ROS Noetic、Gazebo 11、CUDA/NVIDIA 驱动、Python/Node 基础运行时等系统环境。

## 当前工作树位置

```text
/path/to/sio-lio
```

## 启动入口

```bash
cd /path/to/sio-lio
bash scripts/restart_all.sh
```

## 验证入口

```bash
bash scripts/verify_runtime.sh
```
