# store

这里保存语义图文件存储逻辑。

| 文件 | 职责 |
|---|---|
| `scene_graph_store.py` | SceneGraph 版本读写、active version 管理 |

运行数据默认写入：

```text
/path/to/sio-lio/workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/
```

修改重点：

- 历史语义保留；
- active version 切换；
- SceneGraph 读写兼容。
