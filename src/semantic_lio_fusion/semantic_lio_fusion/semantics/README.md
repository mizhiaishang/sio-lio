# semantics

这里是 ConceptGraph 和项目内部 SceneGraph 的连接层。

| 文件 | 职责 |
|---|---|
| `conceptgraph_native.py` | 调用 ConceptGraph native batch pipeline |
| `conceptgraph_importer.py` | 将 ConceptGraph 输出转换为项目内部语义对象 |
| `conceptgraph_runner.py` | ConceptGraph 运行封装 |

修改重点：

- ConceptGraph 运行频率和输入 keyframe：看 `online_semantic_observer.py` 和 `conceptgraph_native.py`。
- ConceptGraph 输出字段映射：看 `conceptgraph_importer.py`。
- SceneGraph 关系构建：看 `conceptgraph_native.py` 中 scenegraph 相关参数。
