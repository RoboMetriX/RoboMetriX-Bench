---
description: 安装 RoboMetriX、获取资产，采集第一条专家轨迹并查看结果。
---

# 开始使用

首次运行使用 Franka Panda 和滑动滑块任务。

## 准备环境与资产 { #environment }

需要 NVIDIA GPU、兼容的驱动、[uv](https://docs.astral.sh/uv/) 和 [Git LFS](https://git-lfs.com/)。基准使用以下版本：

| 组件 | 版本 |
| --- | --- |
| Python | 3.12 |
| Isaac Sim | 6.0.1 |
| Isaac Lab | `release/3.0.0-beta2`，提交 `6a7acb0` |
| CuRobo | 提交 `78fd485` |
| PyTorch / CUDA | 2.10 / 12.8 |

在代码仓库根目录运行：

```bash
mkdir -p third_parties
git clone --branch release/3.0.0-beta2 \
  https://github.com/isaac-sim/IsaacLab.git third_parties/IsaacLab
git clone https://github.com/NVlabs/curobo.git third_parties/curobo
git -C third_parties/IsaacLab checkout 6a7acb0
git -C third_parties/curobo checkout 78fd485

uv sync --frozen --extra direct-eef
```

## 准备资产 { #assets }

在代码仓库根目录运行以下命令，从 [Hugging Face](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets) 下载基准使用的 `Assets/`（约 6.13 GB）。完整仓库约 26.6 GB，另外两组对象库可按需下载。保留 USD 相对路径和各包的[许可及来源说明](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets#sources-and-licenses)。

```bash
uvx --from huggingface_hub hf download RoboMetriX01/RoboMetriX-Assets \
  --repo-type dataset --include 'Assets/*' --local-dir .
export ROBOMETRICX_ASSETS_DIR="$PWD/Assets"
test -f "$ROBOMETRICX_ASSETS_DIR/Room/robot_lab.usd"
```

默认场景为机器人实验室，使用 [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets) 的 CC BY 4.0 家具和 [Poly Haven](https://polyhaven.com/license) 的 CC0 材质、环境光。

场景入口为 `Assets/Room/robot_lab.usd`，家具依赖位于 `Assets/Room/RobotLab/`，公用材质和环境光分别位于 `Assets/Material/`、`Assets/Background/`。分发时保留场景实际引用的资产，以及 `RobotLab/` 中的 `NOTICE.md`、`LICENSE` 和 NVIDIA 原始许可文件。

## 查看已有轨迹

[在线浏览](https://robometrix.github.io/#/explorer)或[下载评测数据](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data)无需安装 Isaac Sim。9 个模型分别在 20 个任务、10 个种子（100–109）和 2 种协议下运行，共 3,600 条轨迹。每条都有逐轮时间线、相机帧和评分，3,599 条附有视频。先读取 [index.json](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data/resolve/main/index.json)，按 `has_video` 判断视频是否可用。公开回放包不含本地仿真录制的 HDF5 或逐步 RGB-D 数据。

## 预览场景 { #preview }

```bash
uv run python scripts/preview_scene.py --task slide_block
```

窗口中应显示机械臂、桌面及带滑块的导轨。无显示器时可运行两步检查场景加载：

```bash
uv run python scripts/preview_scene.py \
  --task slide_block \
  --viz none \
  --max-steps 2
```

## 采集专家数据 { #collect }

采集一个 episode，保存关节状态、动作和评测结果：

```bash
uv run python scripts/run_demo_generation.py \
  --task slide_block \
  --record-output outputs/slide-block \
  --dataset-name slide_block \
  --viz none
```

采集左腕、右腕和俯视相机的 RGB-D 时，使用 `--viz kit` 启用渲染，`HEADLESS=1` 关闭显示窗口：

```bash
HEADLESS=1 uv run python scripts/run_demo_generation.py \
  --task slide_block \
  --record-output outputs/slide-block \
  --dataset-name slide_block_rgbd \
  --viz kit \
  --record-camera-observations
```

## 检查数据与回放 { #inspect }

浏览采集结果：

```bash
uv run python scripts/view_hdf5.py \
  outputs/slide-block/slide_block.hdf5
```

打开命令输出的本地地址，检查关节轨迹和逐帧数据。播放相机视频需要安装 `ffmpeg`。

回放会恢复初始场景、重放动作并重新评测：

```bash
uv run python scripts/replay_episode.py \
  outputs/slide-block/slide_block.hdf5 \
  --task slide_block \
  --viz kit
```

## 下一步

- [任务总览](tasks/index.md)列出任务配置与评分规则。
- [模型评测与回放](policy-evaluation/direct-eef.md)包含按种子复现实验布局及批量运行的命令。
