# workspaces

这里保存当前项目的场景级工作区。

当前主要工作区：

```text
gazebo_office_validation/
```

| 子目录 | 作用 |
|---|---|
| `nonlight_models/` | smart_car Gazebo 模型 |
| `planning/` | 巡检路线 |
| `semantic_lio_store/` | SceneGraph 和在线语义对象 |
| `conceptgraph_native_online/` | ConceptGraph native 在线输入和输出 |
| `runtime_logs/` | Gazebo、感知、dashboard 等运行日志 |
| `autonomous_search_logs/` | 搜索任务日志 |

`runtime_logs/` 和 `autonomous_search_logs/` 可再生成；`planning/`、`nonlight_models/` 和语义存储不要随意删除。
