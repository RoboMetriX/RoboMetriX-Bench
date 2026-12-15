<div align="center">

# RoboMetriX

### 面向视觉语言模型的度量约束操作评测基准

<p>
  <a href="https://robometrix.github.io/"><img src="docs/icons/project.svg" width="17" height="17" alt="" align="center"> 项目主页</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.08560v1"><img src="docs/icons/arxiv.svg" width="17" height="17" alt="" align="center"> 论文</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets"><img src="docs/icons/huggingface.svg" width="20" height="20" alt="" align="center"> 仿真资产</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data"><img src="docs/icons/huggingface.svg" width="20" height="20" alt="" align="center"> 轨迹数据</a> &nbsp;·&nbsp;
  <a href="https://robometrix.github.io/#/explorer"><img src="docs/icons/explorer.svg" width="17" height="17" alt="" align="center"> 在线回放</a>
</p>

<p>
  <a href="https://developer.nvidia.com/isaac/sim"><img src="https://img.shields.io/badge/Isaac%20Sim-6.0.1-76B900?style=flat&logo=nvidia&logoColor=white" alt="Isaac Sim 6.0.1"></a>
  <a href="https://isaac-sim.github.io/IsaacLab/"><img src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?style=flat&logo=nvidia&logoColor=white" alt="Isaac Lab 3.0"></a>
  <a href="https://curobo.org/"><img src="https://img.shields.io/badge/Planner-cuRobo-0E7490?style=flat" alt="cuRobo 运动规划"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-9%20VLMs%20%C2%B7%203%2C600%20Trajs-2563EB?style=flat" alt="评测榜单 — 9 个模型 · 3,600 条轨迹"></a>
</p>

<p>
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p>
  <a href="#overview">项目简介</a> ·
  <a href="#why-robometrix">核心贡献</a> ·
  <a href="#leaderboard">评测榜单</a> ·
  <a href="#key-findings">核心发现</a> ·
  <a href="#task-suite">任务体系</a> ·
  <a href="#framework-highlights">框架特性</a> ·
  <a href="#getting-started">快速开始</a>
</p>

<img src="docs/images/overview.jpg" width="100%" alt="RoboMetriX 总览：度量约束操作任务、配对评测协议、9 个前沿视觉语言模型榜单结果及交互式测量策略发现。">

</div>

---

<a id="overview"></a>

## 项目简介

通用视觉语言模型（VLM）正越来越多地直接根据视觉观测与机器人本体状态输出操作动作。然而，在真实物理世界的机器人操作中，仅完成定性目标往往远远不够——例如将堆叠高度控制在 40 cm 的货架净空内、将铰接机构打开至精确位移，或按指定几何间距装配物体，都需要模型同时具备两项互补能力：

- **交互式度量推理（Interactive Metric Reasoning）**：主动控制相机视角与机械臂运动，结合图像几何变化与本体状态反馈，从环境中获取绝对物理量。
- **度量驱动执行（Metric-Grounded Execution）**：将推理得到的物理量转化为操作决策与物理动作，使最终场景状态精确满足显式数值约束。

**RoboMetriX** 围绕这两项能力构建了包含 **20 个参数化操作任务** 的评测基准，涵盖 **5 大任务类别** 与 **4 类物理量**（长度、角度、面积、体积）。每个回合的数值目标动态变化，所有任务在**匹配的初始场景**和统一的具身接口下支持**两套配对评测协议**：

1. **Embodied Metric QA（具身度量问答）**：允许模型在初始场景中自由控制机械臂调整视角、主动交互采集证据，并提交任务相关的物理量数值估计。
2. **Metric-Constrained Execution（度量约束执行）**：要求模型在线获取场景物理信息并执行操作以满足显式数值目标，依据物理误差与任务硬约束进行连续打分。

---

<a id="why-robometrix"></a>

## 核心贡献与特色

### 主要贡献

- **首创“主动具身度量问答 + 动态数值约束执行”配对基准**：在匹配的初始场景中解耦“物理量获取”与“度量约束操作”，覆盖 20 个回合可变数值目标任务，精准定位模型瓶颈来自度量感知还是物理执行。
- **大规模评测与具身测量行为发现（9 个前沿 VLM · 3,600 条轨迹 · 约 60.3 亿 Tokens）**：系统揭示前沿模型如何自发将机器人变为“测量仪器”（利用可控运动、视觉对齐与物理参考建立绝对尺度），同时发现模型在“量得准”与“做得对”之间存在持续鸿沟。
- **统一、可扩展的多机型开源仿真与评测框架**：基于 **Isaac Sim 6.0.1 / Isaac Lab 3.0** 与 **cuRobo** 构建，提供从图像网格批量生成指定物理尺寸仿真资产的 `OBJ → USD` 管线、统一末端接口下的 **6 种机器人平台** 支持、固定评测集导出、多机多卡自动化评测调度以及交互式网页轨迹回放。

### 与现有基准对比

| 评测基准 | 评测范式 | QA 协议 | 数值目标 | 配对场景 |
| :--- | :--- | :---: | :---: | :---: |
| RoboSpatial-Val | 静态视觉推理 | 空间（视觉） | — | — |
| SpatialRGPT-Bench | 静态视觉推理 | 混合（视觉） | — | — |
| Q-Spatial Bench | 静态视觉推理 | 度量（视觉） | — | — |
| Metric-Bench | 静态视觉推理 | 度量（视觉） | — | — |
| ESI-Bench | 具身评测 | 空间（主动） | — | — |
| BEHAVIOR-Spatial | 具身评测 | 空间（视觉） | 无显式数值目标 | ✓ |
| LIBERO / RoboSPA / VA-Bench / LIBERO-GeoMotion | 具身评测 | — | 无显式数值目标 | — |
| RoboDojo-Sim / Labimus | 具身评测 | — | 固定目标 | — |
| **RoboMetriX (Ours)** | **具身评测** | **度量（主动）** | **回合可变** | **✓** |

<p align="center">
  <img src="docs/images/task_design.jpg" width="90%" alt="RoboMetriX 任务设计：度量约束（长度、角度、面积、体积及复合约束）、环境度量信息与度量驱动操作。">
</p>

---

<a id="leaderboard"></a>

## 评测榜单

我们在 **Franka Panda** 平台上对来自 6 大模型家族的 **9 个前沿 VLM** 进行了全面评测，每个模型在两套协议下各运行 **20 任务 × 10 个随机种子**，累计采集 **3,600 条完整交互轨迹**（消耗约 60.3 亿 Tokens）。分数范围为 **0–100**（越高越好），类别得分为类内任务等权均值，**Mean** 为五大类别等权均值：

- **GAS** — Geometric Attribute Selection（几何属性选择，4 任务）
- **DDC** — Distance & Displacement Control（距离与位移控制，6 任务）
- **ARC** — Angular & Rotational Control（角度与旋转控制，3 任务）
- **SPF** — Spatial Placement & Formation（空间布局与队形构建，5 任务）
- **CGM** — Composite Geometric Manipulation（复合几何操作，2 任务）

每列中 **加粗** 表示最高分，<u>下划线</u> 表示次高分。

### Metric-Constrained Execution（度量约束执行）榜单

| 排名 | 模型 | 推理强度 | GAS | DDC | ARC | SPF | CGM | Mean |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **GPT-6 Astra** | medium | **30.00** | **68.45** | **61.77** | **58.75** | **46.98** | **53.19** |
| 2 | **GPT-6.1 Sol** | medium | <u>27.50</u> | <u>41.23</u> | <u>21.74</u> | <u>31.26</u> | <u>39.28</u> | <u>32.20</u> |
| 3 | **GPT-6.1 Terra** | medium | 22.50 | 23.71 | 15.65 | 7.28 | 17.93 | 17.41 |
| 4 | **Claude Opus 5.5** | medium | 25.00 | 21.81 | 9.81 | 1.27 | 14.20 | 14.42 |
| 5 | **Gemini 4 Hydrogen** | medium | 7.50 | 13.53 | 18.37 | 3.72 | 0.86 | 8.80 |
| 6 | **Kimi K3.1 Pro** | high | 5.00 | 14.31 | 10.56 | 2.71 | 3.33 | 7.18 |
| 7 | **GPT-6 Luna** | medium | 7.50 | 12.22 | 1.29 | 2.37 | 3.82 | 5.44 |
| 8 | **Qwen 3.8 Max** | medium | 10.00 | 6.04 | 2.64 | 2.52 | 0.00 | 4.24 |
| 9 | **DeepSeek V4.1 Flash** | high | 5.00 | 4.49 | 2.47 | 0.00 | 4.80 | 3.35 |

### Embodied Metric QA（具身度量问答）榜单

| 排名 | 模型 | 推理强度 | GAS | DDC | ARC | SPF | CGM | Mean |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **GPT-6 Astra** | medium | **70.54** | **80.54** | <u>75.70</u> | **98.99** | **90.85** | **83.32** |
| 2 | **GPT-6.1 Sol** | medium | <u>38.42</u> | <u>74.47</u> | **85.97** | 91.13 | <u>81.46</u> | <u>74.29</u> |
| 3 | **Claude Opus 5.5** | medium | 23.26 | 67.10 | 59.28 | <u>91.21</u> | 18.39 | 51.85 |
| 4 | **GPT-6.1 Terra** | medium | 32.75 | 48.90 | 46.48 | 53.18 | 25.39 | 41.34 |
| 5 | **Kimi K3.1 Pro** | high | 20.33 | 51.00 | 48.45 | 51.92 | 30.10 | 40.36 |
| 6 | **Qwen 3.8 Max** | medium | 21.26 | 42.26 | 50.27 | 63.61 | 20.58 | 39.60 |
| 7 | **Gemini 4 Hydrogen** | medium | 10.95 | 41.04 | 36.31 | 70.09 | 12.50 | 34.18 |
| 8 | **DeepSeek V4.1 Flash** | high | 10.28 | 40.13 | 19.97 | 39.68 | 15.35 | 25.08 |
| 9 | **GPT-6 Luna** | medium | 13.44 | 24.74 | 13.60 | 18.74 | 19.97 | 18.10 |

### 跨机器人平台执行评测（GPT-6 Astra）

借助统一末端接口，我们在三种不同运动学构型与夹爪配置的机器人上对 **GPT-6 Astra**（medium 推理强度，每平台 20 任务 × 10 种子 = 200 回合）进行了跨平台执行评测：

| 机器人平台 | 机械臂自由度 | GAS | DDC | ARC | SPF | CGM | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UR5e** | 6-DoF | **45.00** | 50.88 | 53.82 | 55.87 | **63.72** | **53.86** |
| **Franka Panda** | 7-DoF | 30.00 | **68.45** | **61.77** | **58.75** | 46.98 | 53.19 |
| **PiPER** | 6-DoF | 32.50 | 24.08 | 25.26 | 13.04 | 18.23 | 22.62 |

<details>
<summary><b>展开全部 20 项任务逐项成绩明细（Execution & QA）</b></summary>

#### 逐任务 Metric-Constrained Execution 得分（10 种子均值）

| 类别 | 任务 | Astra | Sol | Terra | Luna | Opus | DeepSeek | Qwen | Kimi | Hydrogen |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GAS | Length selection | <u>20.00</u> | <u>20.00</u> | <u>20.00</u> | 0.00 | **40.00** | 10.00 | <u>20.00</u> | 0.00 | <u>20.00</u> |
| GAS | Height selection | **20.00** | <u>10.00</u> | **20.00** | 0.00 | 0.00 | 0.00 | <u>10.00</u> | 0.00 | 0.00 |
| GAS | Area selection | **50.00** | 20.00 | <u>40.00</u> | 20.00 | 30.00 | 0.00 | 0.00 | 0.00 | 10.00 |
| GAS | Volume selection | <u>30.00</u> | **60.00** | 10.00 | 10.00 | <u>30.00</u> | 10.00 | 10.00 | 20.00 | 0.00 |
| DDC | Linear sliding | **76.96** | 49.56 | <u>49.63</u> | 28.55 | 29.54 | 7.11 | 17.17 | 43.93 | 48.19 |
| DDC | Drawer pulling | **49.27** | <u>46.22</u> | 18.15 | 0.00 | 42.80 | 5.33 | 8.61 | 6.98 | 19.54 |
| DDC | Object pushing | **71.51** | <u>29.03</u> | 12.50 | 3.80 | 8.71 | 6.66 | 0.00 | 10.57 | 1.61 |
| DDC | Metric overhang push | **89.58** | <u>50.92</u> | 27.04 | 30.55 | 17.74 | 7.81 | 10.49 | 3.06 | 11.42 |
| DDC | Surface-gap placement | **61.14** | <u>60.06</u> | 30.57 | 10.43 | 10.83 | 0.00 | 0.00 | 21.35 | 0.39 |
| DDC | Metric-gap placement | **62.26** | 11.60 | 4.36 | 0.00 | <u>21.25</u> | 0.00 | 0.00 | 0.00 | 0.00 |
| ARC | Pointer rotation | **58.76** | 34.59 | <u>35.17</u> | 0.00 | 4.97 | 0.00 | 0.00 | 22.58 | 0.00 |
| ARC | Rod-angle placement | **71.00** | 24.28 | 11.79 | 3.87 | 12.75 | 3.44 | 7.93 | 9.11 | <u>32.56</u> |
| ARC | Laptop opening | **55.55** | 6.36 | 0.00 | 0.00 | 11.71 | 3.97 | 0.00 | 0.00 | <u>22.55</u> |
| SPF | Polar placement | **69.51** | <u>8.08</u> | 5.68 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4.82 |
| SPF | Two-anchor placement | <u>36.54</u> | **52.50** | 13.70 | 8.27 | 4.01 | 0.00 | 12.61 | 12.17 | 13.80 |
| SPF | Equal-spacing placement | **89.80** | <u>68.75</u> | 6.49 | 0.00 | 2.36 | 0.00 | 0.00 | 1.40 | 0.00 |
| SPF | Rectangle formation | **18.94** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SPF | Circular placement | **78.97** | <u>26.97</u> | 10.52 | 3.57 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| CGM | Arc slide | **54.11** | <u>49.10</u> | 25.44 | 7.64 | 28.34 | 0.00 | 0.00 | 6.65 | 1.72 |
| CGM | Stack to height | **39.86** | <u>29.47</u> | 10.42 | 0.00 | 0.06 | 9.61 | 0.00 | 0.00 | 0.00 |

#### 逐任务 Embodied Metric QA 得分（10 种子均值）

| 类别 | 任务 | Astra | Sol | Terra | Luna | Opus | DeepSeek | Qwen | Kimi | Hydrogen |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GAS | Length selection | **91.56** | 38.71 | <u>72.44</u> | 29.91 | 55.95 | 23.45 | 62.26 | 33.40 | 18.04 |
| GAS | Height selection | <u>57.55</u> | **69.99** | 36.52 | 10.38 | 25.90 | 8.72 | 13.76 | 21.62 | 21.02 |
| GAS | Area selection | **59.98** | <u>23.80</u> | 21.83 | 11.47 | 5.60 | 6.95 | 4.30 | 21.11 | 4.74 |
| GAS | Volume selection | **73.07** | <u>21.20</u> | 0.20 | 2.00 | 5.60 | 2.00 | 4.71 | 5.20 | 0.00 |
| DDC | Linear sliding | **46.11** | <u>45.71</u> | 31.48 | 8.93 | 33.08 | 7.37 | 21.07 | 40.79 | 10.79 |
| DDC | Drawer pulling | 46.69 | **90.02** | <u>46.81</u> | 25.18 | 39.34 | 10.97 | 19.07 | 25.00 | 24.04 |
| DDC | Object pushing | **98.10** | <u>87.33</u> | 48.58 | 24.38 | 82.72 | 46.19 | 27.08 | 51.76 | 6.86 |
| DDC | Metric overhang push | **95.53** | 43.88 | 43.84 | 4.71 | 66.77 | 41.09 | <u>76.60</u> | 68.22 | 47.93 |
| DDC | Surface-gap placement | <u>98.33</u> | **98.45** | 47.42 | 42.77 | 95.49 | 74.70 | 73.57 | 74.22 | 78.63 |
| DDC | Metric-gap placement | **98.47** | 81.43 | 75.28 | 42.45 | <u>85.17</u> | 60.46 | 36.20 | 46.03 | 77.98 |
| ARC | Pointer rotation | <u>94.77</u> | **96.83** | 66.85 | 13.56 | 89.14 | 21.40 | 51.28 | 49.35 | 31.11 |
| ARC | Rod-angle placement | 41.40 | <u>75.59</u> | 52.50 | 10.00 | 69.90 | 23.00 | 69.78 | **76.00** | 61.15 |
| ARC | Laptop opening | **90.93** | <u>85.48</u> | 20.08 | 17.23 | 18.81 | 15.51 | 29.74 | 19.99 | 16.66 |
| SPF | Polar placement | **99.27** | <u>99.05</u> | 55.70 | 9.41 | 95.64 | 32.18 | 73.24 | 55.75 | 80.79 |
| SPF | Two-anchor placement | **98.97** | <u>98.10</u> | 8.79 | 27.73 | 89.07 | 40.61 | 76.06 | 63.07 | 67.50 |
| SPF | Equal-spacing placement | **98.89** | <u>98.30</u> | 37.63 | 19.25 | 89.78 | 50.18 | 37.10 | 32.24 | 64.27 |
| SPF | Rectangle formation | **98.95** | <u>98.93</u> | 84.19 | 9.77 | 83.55 | 29.20 | 63.97 | 56.49 | 67.63 |
| SPF | Circular placement | **98.87** | 61.26 | 79.59 | 27.55 | <u>97.99</u> | 46.24 | 67.67 | 52.04 | 70.24 |
| CGM | Arc slide | **91.41** | <u>71.75</u> | 30.41 | 21.94 | 8.21 | 15.00 | 23.21 | 19.89 | 10.00 |
| CGM | Stack to height | <u>90.29</u> | **91.17** | 20.37 | 18.00 | 28.58 | 15.70 | 17.95 | 40.30 | 15.00 |

</details>

---

<a id="key-findings"></a>

## 核心发现

### 1. 前沿 VLM 会自发将机器人转化为“测量仪器”

对 3,600 条交互轨迹的系统分析表明，领先模型在无需显式标定脚本的情况下，涌现出三类主动物理测量策略：

- **基于图像变化的测量（Image-Change Measurement）**：控制腕部相机执行已知位移（Δx 或 Δz），将像素偏移或透视放大倍率与机器人位移关联，从而反推出绝对长度、深度与物体高度。
- **基于视觉对齐的测量（Visual Alignment Measurement）**：主动移动或旋转相机，使目标特征依次对齐到同一图像参考像素或参考方向，再利用对应时刻的末端 TCP 位姿差值（ΔT = T₂ − T₁）计算真实空间距离、坐标与朝向角。
- **基于交互参考的测量（Interactive Reference Measurement）**：当直接观测不可靠时主动构造物理参考——例如通过双臂协同将另一侧末端作为已知世界坐标的视觉信标，或将积木翻转 90° 后利用夹爪开合行程直接卡尺式量取高度。

### 2. 度量理解与物理执行之间存在显著鸿沟

<p align="center">
  <img src="docs/images/qa_execution_correlation.png" width="66%" alt="9 个前沿视觉语言模型在 Embodied Metric QA 与 Metric-Constrained Execution 上的相关性（Pearson r = 0.92，Spearman r = 0.87）。">
</p>

模型在 Metric QA 与 Execution 上的表现高度相关（**Pearson r = 0.92**，**Spearman r = 0.87**），但所有模型的执行得分均明显低于问答得分：

- **9 个模型中有 7 个**在 Metric QA 上超过 30 分，但在 Execution 上**有 5 个模型低于 10 分**。
- 在 **长度选择（Length Selection）** 与 **体积选择（Volume Selection）** 的 10 组匹配布局中，若直接基于 GPT-6 Astra 的 QA 估计值做最近邻选择，两项任务均能达到 **10/10** 正确；但在独立端到端执行时，其成功率仅分别为 **2/10** 与 **3/10**，主要原因在于模型在执行操作时往往跳过对全部候选物体的系统测量与对比。

### 3. 显式引导测量与比较可显著提升执行成功率

在不改变模型、工具接口、初始布局与步数预算的前提下，仅在指令中要求 GPT-6 Astra 在抓取前逐一测量全部候选并对比目标值（每任务 **40 组全新匹配布局**），执行成功率即大幅跃升：

| 任务（40 组匹配布局） | 原始指令成功率 | 测量引导成功率 | 提升幅度 | 错选物体入区数 |
| :--- | :---: | :---: | :---: | :---: |
| **Length Selection（长度选择）** | 9 / 40 (22.5%) | **25 / 40 (62.5%)** | **+40.0 pp** | 8 / 40 → **1 / 40** |
| **Volume Selection（体积选择）** | 2 / 40 (5.0%) | **15 / 40 (37.5%)** | **+32.5 pp** | 6 / 40 → **5 / 40** |

---

<a id="task-suite"></a>

## 任务体系

<p align="center">
  <img src="docs/images/task_overview.jpg" width="100%" alt="RoboMetriX 全部 20 项操作任务总览，黄色虚线与箭头标注目标物理量约束，蓝色虚线标注几何参考与目标区域。">
</p>

| 任务类别 | 数量 | 涉及物理量 | 包含任务 |
| :--- | :---: | :--- | :--- |
| **几何属性选择（GAS）** | 4 | 长度、高度、面积、体积 | 螺丝刀长度辨别、奶茶杯高度选择、面积辨别、体积辨别 |
| **距离与位移控制（DDC）** | 6 | 直线位移、悬挑长度、表面净距 | 滑动滑块、定距拉抽屉、物体推动、木板定长悬挑、双物体表面间隙放置、表面净间隙放置 |
| **角度与旋转控制（ARC）** | 3 | 旋转角度、相对夹角、铰链开合角 | 指针定角旋转、双杆夹角摆放、笔记本定角开盖 |
| **空间布局与队形构建（SPF）** | 5 | 极坐标、双锚点定位、等距、矩形与圆周布局 | 极坐标放置、双锚点放置、等间距放置、矩形排列、圆周放置 |
| **复合几何操作（CGM）** | 2 | 曲线弧长、组合高度搭建 | 圆弧滑轨滑动、目标高度搭建 |

<details>
<summary><b>查看全部 20 项任务明细（CLI 任务名、QA 查询量、执行目标与文档链接）</b></summary>

| 类别 | 任务（`--task`） | Embodied Metric QA 查询量 | Metric-Constrained Execution 目标 |
| :---: | :--- | :--- | :--- |
| GAS | [螺丝刀长度辨别](docs/tasks/length_select/index.md) (`length_select`) | 5 把螺丝刀各自从批头到柄尾的总长 | 将指定长度的螺丝刀完整放入工具箱，其余留在箱外 |
| GAS | [奶茶杯高度选择](docs/tasks/metric_select/index.md) (`metric_select`) | 5 个候选杯从杯底到吸管顶端的总高 | 将目标杯直立且完整放入红色平台区域 |
| GAS | [面积辨别](docs/tasks/area_select/index.md) (`area_select`) | 10 个盘子/托盘的俯视外轮廓面积 | 将目标物品开口朝上放入红色区域，其余留在区外 |
| GAS | [体积辨别](docs/tasks/volume_select/index.md) (`volume_select`) | 5 个长方体各自的体积 | 将目标长方体完整放入白色区域，其余留在区外 |
| DDC | [滑动滑块](docs/tasks/slide_block/index.md) (`slide_block`) | 指向蓝色端挡的导轨单位向量与滑块顶面三维中心 | 将滑块向蓝色端挡沿轨移动指定距离 |
| DDC | [定距拉抽屉](docs/tasks/pull_drawer/index.md) (`pull_drawer`) | 抽屉向外拉开的单位方向 | 将关闭状态的抽屉拉开指定距离 |
| DDC | [物体推动](docs/tasks/push_object/index.md) (`push_object`) | 苹果的初始 XY 平面中心 | 不抬起苹果，沿 −X 方向推动指定中心位移 |
| DDC | [木板定长悬挑](docs/tasks/metric_overhang_push/index.md) (`metric_overhang_push`) | 木板前端相对平台边缘沿 −X 的初始有符号悬挑 | 沿 −X 推动木板使其悬挑达到指定长度，并保持平放支撑 |
| DDC | [双物体表面间隙放置](docs/tasks/surface_gap_placement/index.md) (`surface_gap_placement`) | 两个魔方的边长与白线的 Y 坐标 | 将两个魔方直立居中放到白线上并满足指定表面净距 |
| DDC | [表面净间隙放置](docs/tasks/metric_gap_placement/index.md) (`metric_gap_placement`) | 固定木块的 XY 平面中心 | 在固定木块两侧直立摆放两瓶洗发水，满足指定左右表面净距 |
| ARC | [指针定角旋转](docs/tasks/rotate_pointer/index.md) (`rotate_pointer`) | 指针转轴的 XY 平面中心 | 从红色零位线顺时针旋转指针至指定角度 |
| ARC | [双杆夹角摆放](docs/tasks/rod_angle/index.md) (`rod_angle`) | 固定灰杆蓝端到红端的朝向角（相对 +X 逆时针） | 将黄杆完整放入圆内，使其相对灰杆形成指定顺时针夹角 |
| ARC | [笔记本定角开盖](docs/tasks/open_laptop/index.md) (`open_laptop`) | 铰链中心 Y 坐标与初始屏幕开合角 | 将屏幕打开至相对底座的指定角度（合拢为 0°） |
| SPF | [极坐标放置](docs/tasks/position_placement/index.md) (`position_placement`) | 红色参考点的 XY 平面中心 | 将可乐瓶直立放到相对红点指定半径与方位角（+X 逆时针）的位置 |
| SPF | [双锚点放置](docs/tasks/two_anchor_placement/index.md) (`two_anchor_placement`) | 红、蓝两参考标记的 XY 平面中心 | 将香水瓶直立放到满足双锚点距离且位于红蓝有向连线指定一侧的位置 |
| SPF | [等间距放置](docs/tasks/equal_spacing/index.md) (`equal_spacing`) | 红白两线的 XY 交点 | 首碗居中放于交点，其余 3 碗沿箭头方向等距直立排列 |
| SPF | [矩形排列](docs/tasks/rectangle_formation/index.md) (`rectangle_formation`) | 红色十字交点的 XY 坐标 | 将 4 个瓶子直立摆放到指定宽 × 高矩形的四个顶点 |
| SPF | [圆周放置](docs/tasks/circular_placement/index.md) (`circular_placement`) | 红色圆心标记的 XY 坐标 | 将 3 个套娃直立摆放到给定半径与三个方位角的圆周位置 |
| CGM | [圆弧滑轨滑动](docs/tasks/arc_slide_block/index.md) (`arc_slide_block`) | 滑块圆弧轨迹的 XY 圆心与半径 | 将滑块向蓝色端挡沿圆弧移动指定弧长 |
| CGM | [目标高度搭建](docs/tasks/stack_to_height/index.md) (`stack_to_height`) | 6 块积木各自的高度 | 自选积木组合在绿色区域内搭建出指定高度的稳定单塔 |

</details>

---

<a id="framework-highlights"></a>

## 框架特性

- **统一工具调用接口**：模型通过三个结构化工具与环境交互——`move_eef`（环境坐标系下的末端 TCP 绝对位置 [m]、姿态 `pitch_deg` / `roll_deg` / `yaw_deg` [°] 与归一化夹爪开合 `[0, 1]`）、`done`（宣告操作完成）和 `answer`（提交度量问答数值），同时接收三路 640×480 RGB 相机（全局 + 左/右腕部）图像与实时机器人本体状态反馈。
- **高保真物理仿真与碰撞规划**：基于 **Isaac Sim 6.0.1 / Isaac Lab 3.0**（120 Hz 物理步进 / 30 Hz 控制频率），结合 **cuRobo** 实现双臂联合轨迹规划及自碰撞、双臂互碰与环境夹具避障。
- **支持 6 种机器人平台**（配置位于 `configs/robots/`）：

| 机器人平台 | 配置文件 | 机械臂自由度 | 夹爪行程 |
| :--- | :--- | :---: | :---: |
| **Franka Panda** | `configs/robots/franka_panda.yml` | 7 | 0 – 80 mm |
| **UR5e** | `configs/robots/ur5e.yml` | 6 | 0 – 87.1 mm |
| **ARX-X5** | `configs/robots/x5.yml` | 6 | 0 – 88 mm |
| **PiPER** | `configs/robots/piper.yml` | 6 | 0 – 100 mm |
| **Airbot Play** | `configs/robots/airbot_play.yml` | 6 | 0 – 80 mm |
| **YAM** | `configs/robots/yam.yml` | 6 | 0 – 93.9 mm |

- **度量缩放 3D 资产生成管线**（`src/robometricx/assets_gen/`）：支持将图像重建或自定义 OBJ 网格按表格元数据批量转换为带精确物理尺寸、质量、摩擦系数与碰撞体的 USD 资产，可由同一视觉来源快速派生多尺寸任务物体。
- **可复现分布式评测与回放**：支持冻结跨模型对比用的固定评测集（`scripts/export_evaluation_set.py`）、可断点续跑的多卡/多机并行评测（`scripts/run_direct_eef_experiment.py`、`scripts/run_direct_eef_campaign.py`）、论文口径自动评分（`scripts/score_completed_experiments.py`）、HDF5 RGB-D 数据录制以及交互式网页轨迹回放（`agent/<episode_id>/index.html`）。

---

<a id="getting-started"></a>

## 快速开始

### 环境安装

需要 Linux、Python 3.12、兼容的 NVIDIA GPU 与驱动、[Git LFS](https://git-lfs.com/) 和 [uv](https://docs.astral.sh/uv/)。按照[环境配置指南](docs/getting-started.md#environment)拉取锁定版本的 **Isaac Lab**（`release/3.0.0-beta2` @ `6a7acb0`）和 **cuRobo**（`78fd485`），随后同步依赖：

```bash
git clone https://github.com/RoboMetriX/RoboMetriX-Bench.git
cd RoboMetriX-Bench
mkdir -p third_parties
git clone --branch release/3.0.0-beta2 \
  https://github.com/isaac-sim/IsaacLab.git third_parties/IsaacLab
git clone https://github.com/NVlabs/curobo.git third_parties/curobo
git -C third_parties/IsaacLab checkout 6a7acb0
git -C third_parties/curobo checkout 78fd485

uv sync --frozen --extra direct-eef
uv run --no-sync robometricx --help
```

<a id="assets"></a>

### 资产与数据准备

在代码仓库根目录运行以下命令，从 [Hugging Face](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets) 下载基准使用的 `Assets/`（约 6.13 GB）。完整仓库约 26.6 GB，另外两组对象库可按需下载。保留 USD 相对路径和各包的[许可及来源说明](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets#sources-and-licenses)。

```bash
uvx --from huggingface_hub hf download RoboMetriX01/RoboMetriX-Assets \
  --repo-type dataset --include 'Assets/*' --local-dir .
export ROBOMETRICX_ASSETS_DIR="$PWD/Assets"
test -f "$ROBOMETRICX_ASSETS_DIR/Room/robot_lab.usd"
```

### 查看已有轨迹

[在线浏览](https://robometrix.github.io/#/explorer)或[下载评测数据](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data)无需安装 Isaac Sim。9 个模型分别在 20 个任务、10 个种子（100–109）和 2 种协议下运行，共 3,600 条轨迹。每条都有逐轮时间线、相机帧和评分，3,599 条附有视频。先读取 [index.json](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data/resolve/main/index.json)，按 `has_video` 判断视频是否可用。公开回放包不含本地仿真录制的 HDF5 或逐步 RGB-D 数据。

### 模型配置

复制示例策略配置文件，在副本中填写支持图像输入与工具调用的 `base_url` 和 `model`，并按服务商设置 `api_protocol` 为 `responses` 或 `chat_completions`。更多参数（推理强度、图像历史、费用估算等）见 [Direct EEF 指南](docs/policy-evaluation/direct-eef.md)。

```bash
cp configs/policies/direct_eef.yml configs/policies/direct_eef.local.yml
read -rsp 'Policy API key: ' ROBOMETRICX_POLICY_API_KEY
export ROBOMETRICX_POLICY_API_KEY
```

### 运行示例

无显示器服务器请在命令前添加 `HEADLESS=1`，每次运行建议使用独立的 `--output-dir`。以下两条命令在完全一致的初始布局（`--base-seed 100`）下分别运行配对协议：

**Embodied Metric QA（具身度量问答）**

```bash
uv run --no-sync robometricx --task slide_block --evaluation-mode qa \
  --episodes 1 --base-seed 100 --policy-config configs/policies/direct_eef.local.yml \
  --output-dir outputs/qa --viz kit
```

**Metric-Constrained Execution（度量约束执行）**

```bash
uv run --no-sync robometricx --task slide_block --evaluation-mode original \
  --episodes 1 --base-seed 100 --policy-config configs/policies/direct_eef.local.yml \
  --output-dir outputs/original --viz kit
```

**全量 20 任务多卡并行评测与汇总评分**

```bash
# 在 8 张 GPU 上运行全部 20 个任务 × 10 个种子（共 200 回合）
# 可通过 --robot-config configs/robots/<robot>.yml 切换机器人平台
uv run --extra direct-eef python scripts/run_direct_eef_experiment.py \
  --policy-config configs/policies/direct_eef.local.yml \
  --model gpt-4.1 --reasoning-effort medium \
  --robot-config configs/robots/franka_panda.yml --evaluation-mode original \
  --episodes 10 --base-seed 100 --gpus 0,1,2,3,4,5,6,7

# 生成论文口径的类别均衡评分表
uv run --no-sync python scripts/score_completed_experiments.py --root outputs/campaign
```

### 输出、回放与评分规则

- **结果与回放**：`results.json` 记录每回合的成功状态、物理误差与硬约束检查结果；开启录制后，HDF5 轨迹/RGB-D 数据与交互式网页回放（`agent/<episode_id>/index.html`）保存在同一输出目录。
- **Embodied Metric QA 评分**：对每个查询量按线性误差规则从 100 分递减至 0 分（零分截断阈值：长度/位置/距离 **1 cm**、角度/方向 **1°**、面积 **2 cm²**、体积 **5 cm³**），并对全部查询量等权平均；缺失或无效答案计 0 分且仍计入分母。
- **Metric-Constrained Execution 评分**：连续型任务取所有度量约束子分数的**最小值**（截断阈值：1 cm / 1°），再乘以二值硬约束指示器 `V`（任一必要硬约束失败即得 0 分）；离散选择任务仅在选择正确且满足全部硬约束时得 100 分，否则得 0 分。
- **榜单汇总**：QA 与 Execution 分别汇总——单任务对 10 个种子取均值，类别内对各任务等权平均，最终对五大类别等权平均；由 [scripts/score_completed_experiments.py](scripts/score_completed_experiments.py) 自动计算。

---

## 文档与代码目录

- **文档导航**：[开始使用](docs/getting-started.md) · [任务总览](docs/tasks/index.md) · [Direct EEF 与多机评测指南](docs/policy-evaluation/direct-eef.md) · [OBJ → USD 度量资产管线](src/robometricx/assets_gen/README.zh-CN.md)
- **目录结构**：
  - `configs/` — 任务配置、物体集合、场景/相机/策略预设以及 6 种机器人平台配置。
  - `src/robometricx/tasks/` — 20 个参数化任务的实现与注册表。
  - `src/robometricx/assets_gen/` — 按物理尺寸与质量元数据批量生成碰撞就绪 USD 资产的转换管线。
  - `scripts/` — 场景预览、专家演示采集、HDF5 浏览/回放、固定评测集导出、多卡/多机评测启动器及批量评分脚本。

## 引用

```bibtex
@misc{gong2026robometrix,
  title = {{RoboMetriX}: Benchmarking Metric-Constrained Manipulation for Vision-Language Models},
  author = {Yuchen Gong and Yi Zhang and Jiahui Xu and Junhao Li and Xin Wen and Fengjun Zhong and Ruihao Gong and Geng Wu and Richard Jiarui Tong and ShuJie Wang and Zhongliang Qiao and Xianglong Liu},
  year = {2026},
  eprint = {2612.08560},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.08560v1}
}
```

## 许可协议

本项目代码基于 [MIT License](LICENSE) 开源。
