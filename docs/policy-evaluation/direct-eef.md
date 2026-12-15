# Direct EEF Agent

Direct EEF Agent 根据 RGB、机器人状态和任务指令生成末端目标，运行单环境双臂评测。

## 配置与运行 { #configuration }

完成[环境与资产准备](../getting-started.md#environment)，从项目根目录执行。回放视频需要 `ffmpeg`：

```bash
uv sync --extra direct-eef
cp configs/policies/direct_eef.yml configs/policies/direct_eef.local.yml
```

填写本地配置的 `base_url` 和 `model`，通过 `ROBOMETRICX_POLICY_API_KEY` 提供凭据，服务须支持图像输入和工具调用。`api_protocol` 默认 `responses`，Chat Completions 网关设为 `chat_completions`。通过 `--policy-config` 选择配置文件。

```bash
HEADLESS=1 uv run python scripts/run_policy_evaluation.py \
  --policy-config configs/policies/direct_eef.local.yml \
  --task slide_block \
  --episodes 1 --base-seed 100 --max-steps 1200 \
  --output-dir outputs/direct-eef \
  --record-camera-observations --viz kit
```

默认机械臂为 Franka Panda，`--robot-config` 可选择 `configs/robots/` 下的其他配置。

`max_llm_calls` 限制每个 episode 的模型调用次数；`timeout_s` 为单次请求尝试的超时秒数；`max_retries` 为额外重试次数。

`image_history: recent` 保留最近两轮图片，`full` 保留当前 episode 的全部图片。`reasoning_effort: null` 使用服务默认推理设置。

`pricing` 按实际币种和每百万 token 单价填写，设为 `null` 关闭费用估算。缓存写入价按 TTL 填入 `cache_write_per_million`，无独立写入费用时使用 `{}`。用 `--model` 切换模型会关闭费用估算，需估算费用时在 YAML 中同时设置 `model` 和 `pricing`。

## 全部 20 个任务并行评测

以下在 8 张 GPU 上运行 seed 100–109，共 200 个 episode。已接受 NVIDIA Omniverse EULA 的服务器可设置 `OMNI_KIT_ACCEPT_EULA=YES`。

```bash
uv run --extra direct-eef python scripts/run_direct_eef_experiment.py \
  --policy-config configs/policies/direct_eef.local.yml \
  --model gpt-4.1 --reasoning-effort high \
  --robot-config configs/robots/franka_panda.yml --evaluation-mode original \
  --episodes 10 --base-seed 100 --gpus 0,1,2,3,4,5,6,7
```

每组实验每卡运行一个 worker，`--batch-size` 默认每批 5 个 episode；开启录制时每批为 1。`--gpus all` 使用全部 GPU，也可指定卡号。

实验保存在 `outputs/direct-eef-experiments/`，按配置匹配续跑目录；独立重复实验用 `--output-dir` 指定新目录。

按 Ctrl+C 停止，执行原命令续跑；`--dry-run` 查看剩余数量。有效结束包括接受 `done`、`answer`、`give_up`，或耗尽控制步数、模型调用预算，得 0 分也保留。中断、异常和连续无效工具调用的 seed 从头补跑。续跑可调整 GPU、批大小和 `--timeout-s`。

worker 退出或停滞后自动补跑缺失 seed，`--seed-retries` 默认 2 次；`--worker-idle-timeout` 默认 600 秒，实际阈值至少比请求超时长 30 秒。鉴权或模型配置错误会停止评测。修复后执行原命令，缺失项和日志见 `summary.json` 的 `missing_seeds`、`worker_errors`。

### 多模型、多服务器评测

在 `configs/evaluation/campaign.yml` 中配置模型、节点和共享输出目录。各节点使用相同代码、配置和共享目录，准备好 `.local.yml` 与[固定评测集](#evaluation-set)后查看进度：

```bash
.venv/bin/python scripts/run_direct_eef_campaign.py \
  --config configs/evaluation/campaign.yml status
```

在 `nodes` 中每台服务器分别启动，`--node` 与配置名称一致。全部节点登记后开始派发：

```bash
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u scripts/run_direct_eef_campaign.py \
  --config configs/evaluation/campaign.yml run --node node-a
```

所有模型共享 GPU，每个 worker 执行一个 task/seed。`workers_per_gpu` 限制每卡并发。每个模型的 `max_workers` 必填：整数限制该模型跨节点的总并发，`{qa: 40, original: 40}` 则分别限制两种模式的跨节点并发。上限按 API key 的实际并发预算配置，共享 key 的模型须共同分配预算。`min_free_gpu_mib` 预留显存，`cpu_threads` 限制 worker 线程数。

已有目录、task 分组和有效结果直接复用；旧 launcher 退出后接管，之后统一用 campaign 续跑。节点异常退出时，在原节点重新执行启动命令即可恢复。

鉴权、模型配置或 `insufficient_user_quota` 错误会暂停对应模型。修复服务后执行 `retry` 恢复模型并重置 seed 重试额度；已退出的节点需重新启动：

```bash
.venv/bin/python scripts/run_direct_eef_campaign.py \
  --config configs/evaluation/campaign.yml retry --model gpt-4.1
```

`seed_retries` 为每个 seed 的额外尝试次数。节点进度和服务错误位于共享输出目录的 `.campaign/`。完成后合并 task 分组生成评分表：

```bash
.venv/bin/python scripts/score_completed_experiments.py --root outputs/campaign
```

### 固定评测集，跨实验复用 { #evaluation-set }

生成固定任务布局与配置，输出须使用新文件名：

```bash
uv run python scripts/export_evaluation_set.py generate \
  --base-seed 100 --episodes 10 --robot-config configs/robots/franka_panda.yml \
  --output outputs/evaluation-sets/franka-100-109.json
```

也可从已完成的实验导出，`RUN_DIR` 指向含有 `experiment.json` 的目录：

```bash
uv run python scripts/export_evaluation_set.py from-run "$RUN_DIR" \
  --output outputs/evaluation-sets/baseline.json
```

后续实验加载同一文件中的全部任务和 seed：

```bash
uv run --extra direct-eef python scripts/run_direct_eef_experiment.py \
  --evaluation-set outputs/evaluation-sets/franka-100-109.json \
  --policy-config configs/policies/direct_eef.local.yml \
  --model gpt-4.1 --reasoning-effort high --gpus all
```

跨机械臂对比时，生成布局的摆放范围须位于各机械臂工作空间内，运行时用 `--robot-config` 切换。

## 动作约定

- 坐标系：提示词、动作、状态和 QA 答案均使用环境坐标系。+X 从左臂基座指向右臂基座，+Y 指向桌面远侧，+Z 向上。
- 位置：两指中心 TCP 在环境坐标系下的绝对位置，单位为米。
- 姿态：单位为度；零角度表示沿环境 −Z 抓握、夹爪开口沿环境 X。`pitch_deg`、`roll_deg`、`yaw_deg` 依次绕环境 +X、+Y、+Z 旋转。
- 夹爪：0 为全闭，1 为全开；机械臂运动完成后执行夹爪动作。

## 评测模式 { #visual-assistance }

`--evaluation-mode original|visual_assisted|qa` 选择模式，默认使用任务配置的 `evaluation.mode`。

| 模式 | 任务形式 |
| --- | --- |
| `original` | 根据原始场景完成操作 |
| `visual_assisted` | 借助额外的标尺等视觉辅助完成操作 |
| `qa` | 观察初始场景，用 `answer` 提交数值答案 |

各模式共用同一配置与 seed 的初始布局和目标。任务支持的模式、提示词、QA 答案格式和评分见[任务总览](../tasks/index.md)。

`--max-steps` 设置控制步预算；操作结束后另计 `success_stability_steps` 个稳定验证步，默认 10 步。QA 按初始布局评分，提交有效答案后结束，未提交有效答案得 0 分。

## 碰撞规划 { #collision-planning }

默认 `planning_mode: joint`：双臂目标联合求解，单臂目标独立规划，均复核双臂轨迹碰撞。

CuRobo 检查机器人自碰撞、双臂互碰、桌面、相机支架和 `kinematic: true` 的固定刚体夹具。关节物体、可移动物体和手持物体仅参与仿真物理碰撞。

任务的 `eef_collision_notes` 写入 `move_eef` 工具说明；更换物体或规划范围时同步更新。

## 查看结果

| 文件 | 内容 |
| --- | --- |
| `experiment.json`、`configs/` | 实验配置、代码版本与布局 |
| `summary.json` | 有效完成数、逐任务统计、`missing_seeds`、`invalid_episodes` 和 `worker_errors` |
| `episodes.csv` | 结束或中断后生成的逐任务、逐 seed 结果、耗时、费用和回放路径 |
| `runs/<任务>/<批次>/` | worker 日志、`results.json` 和 `agent/` 回放 |

单任务运行的结果直接保存在输出目录的 `results.json`，重复使用目录会覆盖同名结果与录制。`success` 表示任务成功，`episodes[].metrics` 保存评分指标。

成功率以有效完成数为分母，数值指标对实际报告的样本求均值；硬性指标按物体逐项统计达标率。`steps` 含 `verification_steps`；`wall_time_s` 为重置至评分完成的秒数；`usage` 包含重试请求；`cost.estimated_amount` 为配置币种下的费用估算。

通过 HTTP 服务打开 `agent/<episode_id>/index.html` 查看回放：

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory outputs/direct-eef
```

打开[示例回放](http://127.0.0.1:8000/agent/demo-seed-100/index.html)。

视频导出失败或中断后，用已保存的画面重建回放：

```bash
uv run python scripts/recover_agent_recording.py outputs/direct-eef/agent/demo-seed-100
```

`--record` 将关节与动作写入 `episodes.hdf5`，`--record-camera-observations` 同时保存 RGB-D。用[数据浏览与回放工具](../getting-started.md#inspect)打开录制数据。
