# GitHub 版运行说明

此仓库是可上传到 GitHub 的源码版本，只包含当前项目需要维护的代码、脚本、文档和轻量仿真资产。

以下内容不会提交到 GitHub：

- `deps/` 下的大模型、ConceptGraph、Grounded-Segment-Anything、micromamba 环境和离线 wheel；
- `openclaw/.openclaw/` 下的 QQBot 私有状态、会话、设备认证和运行日志；
- `configs/vnc/passwd` 与 `configs/vnc/vnc-password.txt`；
- `.env`、`*.private.bash` 和 API key；
- 运行产生的 keyframes、SceneGraph 版本、日志、缓存和 pid。

## 克隆后需要补齐的内容

1. 安装系统依赖：ROS Noetic、Gazebo 11、CUDA/NVIDIA 驱动、Python3、Node.js、npm、Xvfb、x11vnc、openbox。
2. 安装或恢复 `deps/`：
   - `deps/Grounded-Segment-Anything/`
   - `deps/conceptgraph/`
   - `deps/conceptgraph_weights/open_clip_pytorch_model.bin`
   - `deps/micromamba-root/`
   - `deps/micromamba-bin/micromamba`
3. 在 `deps/conceptgraph/env_vars.semantic_lio.bash` 或本地 shell 中配置模型 API：
   - `OPENAI_API_KEY` 或 `INFINI_AI_API_KEY`
   - `OPENAI_API_BASE` 或 `INFINI_AI_BASE_URL`
   - `OPENAI_CHAT_MODEL`
4. 生成 VNC 密码文件：

```bash
mkdir -p configs/vnc
x11vnc -storepasswd '你的VNC密码' configs/vnc/passwd
chmod 600 configs/vnc/passwd
```

5. 安装 OpenClaw 依赖并初始化 QQBot 私有配置：

```bash
cd openclaw
npm install
# 根据实际 QQBot/OpenClaw 接入方式生成 openclaw/.openclaw/openclaw.json
```

## 启动

```bash
cd /path/to/sio-lio
export WORKTREE_ROOT="$PWD"
bash scripts/post_unpack_check.sh
bash scripts/restart_all.sh
```

VNC 默认端口：

- `localhost:5903`：主流程可视化；
- `localhost:5904`：任务规划、行为树与模型反馈。

## GitHub 推送注意

普通 GitHub 仓库不适合提交 45G 级模型和环境目录，也不能提交密钥。大文件应通过单独的模型下载脚本、内网制品库、网盘或 GitHub Release/Git LFS 管理。
