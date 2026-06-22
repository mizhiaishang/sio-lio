# GitHub 上传版文件变更说明

本文档记录将当前 WMNavigation / semantic_lio_fusion 工作树整理为 GitHub 可上传版本时做过的文件级处理。

## 处理目标

原始迁移工作树包含源码、仿真资产、运行日志、模型权重、第三方依赖、OpenClaw 私有状态和 VNC 配置。直接上传普通 GitHub 仓库会遇到三个问题：

- 体积过大，`deps/` 和迁移压缩包达到数十 GB；
- 包含本地私有配置，例如 QQBot 状态、VNC 密码和 API 环境文件；
- 运行产物会污染仓库，降低后续学习和维护效率。

因此本次上传版只保留可维护、可审查、可迁移的项目内容。

## 新增文件

### `.gitignore`

新增仓库级忽略规则，排除以下内容：

- 运行状态：`runtime/`、VNC 日志、ROS/Gazebo 日志、SceneGraph 版本、keyframes、在线检测缓存；
- 私有配置：`.env`、`*.private.bash`、`configs/vnc/passwd`、`configs/vnc/vnc-password.txt`、`openclaw/.openclaw/`；
- 大型依赖：`deps/*`，但保留 `deps/README.md` 和 `deps/.gitignore`；
- Node 依赖：`openclaw/node_modules/`；
- 构建缓存：`build/`、`devel/`、`install/`、`__pycache__/` 等；
- 大型模型/包文件：`*.pth`、`*.pt`、`*.bin`、`*.whl`、`*.zip` 等。

### `GITHUB_SETUP.md`

新增 GitHub 克隆后的恢复运行说明，明确 GitHub 版不包含：

- Grounded-SAM / ConceptGraph / LLaVA 等大模型和第三方依赖；
- micromamba 环境和离线 wheel；
- OpenClaw 私有状态；
- VNC 密码；
- API key 和本地环境文件；
- 运行日志与在线缓存。

文档中给出了克隆后需要补齐的依赖、VNC 密码生成方式、OpenClaw 初始化方式和启动命令。

### `configs/vnc/README.md`

新增 VNC 密码文件说明。密码文件不进入 Git，运行前需要本地执行：

```bash
mkdir -p configs/vnc
x11vnc -storepasswd '你的VNC密码' configs/vnc/passwd
chmod 600 configs/vnc/passwd
```

### `openclaw/.gitignore`

新增 OpenClaw 局部忽略规则：

- `openclaw/.openclaw/`
- `openclaw/node_modules/`

这样可以保留 `package.json`、`package-lock.json` 和启动脚本，同时避免提交 QQBot 私有运行状态。

### `deps/.gitignore`

新增依赖目录局部忽略规则。默认忽略 `deps/` 下全部大依赖，仅保留说明文件。

## 修改文件

### `scripts/post_unpack_check.sh`

将部分强制失败项改为警告项，使 GitHub 源码版可以完成基础检查：

- 缺少 `configs/vnc/passwd` 时提示用户本地生成；
- 缺少 Grounded-SAM、ConceptGraph 权重时提示恢复本地依赖；
- 缺少 `openclaw/.openclaw/openclaw.json` 时提示初始化 OpenClaw/QQBot；
- 缺少 `deps/micromamba-bin/micromamba` 时提示恢复依赖。

保留源码、脚本、Gazebo world、巡检路线、ROS package 等关键文件的检查。

### `src/semantic_lio_fusion/launch/gazebo_semantic_search_runtime.launch`

新增 `worktree_root` 参数：

```xml
<arg name="worktree_root" default="$(optenv WORKTREE_ROOT /root/sio-lio)"/>
```

并将默认路径从固定 `/zhuanyi/WMNavigation_Worktree/...` 改为基于 `worktree_root` 的可迁移路径，覆盖范围包括：

- SceneGraph store；
- OpenClaw QQBot sessions；
- autonomous search 日志；
- 自动巡检路线；
- online semantic observer 日志；
- ConceptGraph native workspace；
- ConceptGraph 根目录；
- micromamba 根目录。

### `src/semantic_lio_fusion/launch/autonomous_search.launch`

新增 `worktree_root` 参数，并将以下默认路径改成可迁移路径：

- `btgen_import_path`
- `log_dir`
- `auto_patrol_route`
- `auto_patrol_log_dir`

## 清理内容

GitHub 上传版没有提交以下运行生成物：

- `runtime/`
- `remote-desktop/logs/`
- `workspaces/gazebo_office_validation/runtime_logs/`
- `workspaces/gazebo_office_validation/autonomous_search_logs/`
- `workspaces/gazebo_office_validation/conceptgraph_native_online/keyframes/`
- `workspaces/gazebo_office_validation/conceptgraph_native_online/runs/`
- `workspaces/gazebo_office_validation/semantic_lio_store/scene_graph/versions/`
- `workspaces/gazebo_office_validation/semantic_lio_store/online_semantic_objects/`
- `workspaces/gazebo_office_validation/semantic_lio_store/conceptgraph_native_import/`

同时删除了副本中残留的在线运行 manifest：

- `workspaces/gazebo_office_validation/conceptgraph_native_online/record3d_dataset/online_native/semantic_lio_manifest.json`

该文件记录旧机器上的绝对路径，属于运行产物，不适合提交。

## 保留内容

GitHub 上传版保留了项目核心内容：

- `src/semantic_lio_fusion/`：ROS package、在线语义搜索、轻量建图、可视化、巡检执行、QQBot bridge；
- `src/WMNavigation/ambiguous_bt_planner/`：模糊指令行为树规划逻辑；
- `scripts/`：启动、停止、检查、路径准备脚本；
- `configs/`：运行环境模板；
- `assets/gazebo_office_dataset/`：轻量 Gazebo office 仿真资产；
- `workspaces/gazebo_office_validation/planning/`：已知地图内巡检路线；
- `openclaw/`：OpenClaw 启动脚本和 Node package 配置；
- `docs/`：项目结构、运行链路、接口和学习说明。

## 验证结果

上传前执行过以下检查：

```bash
bash -n scripts/*.sh src/semantic_lio_fusion/tools/*.sh
python3 -m py_compile $(find src remote-desktop -type f -name '*.py')
find . -type f -size +90M
```

结果：

- Shell 脚本语法检查通过；
- Python 语法检查通过；
- 没有超过 90MB 的单文件；
- 没有提交真实 API key、VNC 密码或 OpenClaw 私有配置；
- GitHub SSH 推送已通过。

## 当前 GitHub 分支

远程仓库：

```text
git@github.com:mizhiaishang/sio-lio.git
```

分支：

```text
main
```

首次提交：

```text
c726bd8 Initial semantic LIO navigation worktree
```

## 后续使用建议

后续开发建议继续以 `/root/sio-lio` 作为 GitHub 维护目录。原始完整迁移工作树 `/zhuanyi/WMNavigation_Worktree` 可作为运行验证和大依赖恢复来源，但不应直接整体提交到普通 GitHub 仓库。
