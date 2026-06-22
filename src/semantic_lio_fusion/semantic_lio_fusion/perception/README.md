# perception

这里是视觉检测服务和检测结果适配。

| 文件 | 职责 |
|---|---|
| `grounded_sam_service.py` | 常驻 GPU 的 Grounded-SAM HTTP 服务 |
| `backends.py` | 检测结果结构、Grounded-SAM 客户端、标签规范化 |

当前在线语义不使用旧 VLM 直接画框后端；检测框来自 ConceptGraph native 链路中的 Grounded-SAM 服务。

修改重点：

- 调检测类别、阈值、设备：优先看 launch 参数和 `configs/runtime/runtime.env`。
- 调检测服务协议或 bbox 解析：看 `backends.py`。
- 调服务启动和模型加载：看 `grounded_sam_service.py`。
