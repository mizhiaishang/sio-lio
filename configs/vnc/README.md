# VNC 配置

`passwd` 和明文密码文件不进入 Git。

运行前执行：

```bash
mkdir -p configs/vnc
x11vnc -storepasswd '你的VNC密码' configs/vnc/passwd
chmod 600 configs/vnc/passwd
```
