# assets

这里保存只读仿真资产。

| 路径 | 作用 |
|---|---|
| `gazebo_office_dataset/extracted/service.world` | 当前 Gazebo office 世界 |
| `gazebo_office_dataset/extracted/map/` | 保留的地图资产 |

smart_car 模型不在这里，而在：

```text
workspaces/gazebo_office_validation/nonlight_models/smart_car/
```

这样区分的原因是：`assets/` 保存场景资产，`workspaces/` 保存当前验证场景的可运行工作数据。
