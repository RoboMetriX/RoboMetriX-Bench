<div align="center">

# RoboMetriX

### Benchmarking Metric-Constrained Manipulation for Vision-Language Models

<p>
  <a href="https://robometrix.github.io/"><img src="docs/icons/project.svg" width="17" height="17" alt="" align="center"> Project page</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2612.08560v1"><img src="docs/icons/arxiv.svg" width="17" height="17" alt="" align="center"> Paper</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets"><img src="docs/icons/huggingface.svg" width="20" height="20" alt="" align="center"> Simulation assets</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data"><img src="docs/icons/huggingface.svg" width="20" height="20" alt="" align="center"> Trajectory data</a> &nbsp;·&nbsp;
  <a href="https://robometrix.github.io/#/explorer"><img src="docs/icons/explorer.svg" width="17" height="17" alt="" align="center"> Explorer</a>
</p>

<p>
  <a href="https://developer.nvidia.com/isaac/sim"><img src="https://img.shields.io/badge/Isaac%20Sim-6.0.1-76B900?style=flat&logo=nvidia&logoColor=white" alt="Isaac Sim 6.0.1"></a>
  <a href="https://isaac-sim.github.io/IsaacLab/"><img src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?style=flat&logo=nvidia&logoColor=white" alt="Isaac Lab 3.0"></a>
  <a href="https://curobo.org/"><img src="https://img.shields.io/badge/Planner-cuRobo-0E7490?style=flat" alt="cuRobo Motion Planning"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.12"></a>
  <a href="#leaderboard"><img src="https://img.shields.io/badge/Leaderboard-9%20VLMs%20%C2%B7%203%2C600%20Trajs-2563EB?style=flat" alt="Leaderboard — 9 VLMs · 3,600 Trajectories"></a>
</p>

<p>
  <b>English</b> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#why-robometrix">Why RoboMetriX</a> ·
  <a href="#leaderboard">Leaderboard</a> ·
  <a href="#key-findings">Key Findings</a> ·
  <a href="#task-suite">Task Suite</a> ·
  <a href="#framework-highlights">Framework</a> ·
  <a href="#getting-started">Getting Started</a>
</p>

<img src="docs/images/overview.jpg" width="100%" alt="RoboMetriX overview showing metric-constrained manipulation tasks, paired evaluation protocols, leaderboard results across 9 frontier VLMs, and emergent interactive measurement strategies.">

</div>

---

<a id="overview"></a>

## Overview

General-purpose vision-language models (VLMs) can increasingly generate robot actions directly from visual observations and proprioceptive feedback, yet real-world manipulation rarely stops at qualitative task completion. Fitting a stack within a 40 cm clearance, opening an articulated mechanism by an exact displacement, or placing components under specified geometric clearances requires two complementary capabilities:

- **Interactive Metric Reasoning** — actively moving cameras, probing the scene, and combining visual changes with robot-state feedback to acquire absolute physical measurements.
- **Metric-Grounded Execution** — translating those measurements into manipulation decisions and physical actions that satisfy explicit numerical constraints.

**RoboMetriX** evaluates both capabilities across **20 parameterized manipulation tasks** spanning **5 categories** and **4 physical quantity types** (lengths, angles, areas, and volumes). Numerical targets vary across episodes, and every task runs under **two paired protocols in matched initial scenes** with a shared embodied interface:

1. **Embodied Metric QA**: Agents retain full robot control to gather physical evidence through viewpoint changes and interaction before reporting task-relevant numerical quantities.
2. **Metric-Constrained Execution**: Agents acquire scene metric information on the fly and physically manipulate objects to realize the instructed numerical goals, scored by physical error under task-specific validity conditions.

---

<a id="why-robometrix"></a>

## Why RoboMetriX?

### Key Contributions

- **Paired Active Measurement & Variable-Goal Manipulation**: Unlike static visual QA benchmarks or qualitative/fixed-target manipulation suites, RoboMetriX pairs active physical measurement with episode-varying numerical manipulation on matched scenes, directly diagnosing whether failures stem from metric perception or physical execution.
- **Large-Scale Behavioral Study (9 Frontier VLMs · 3,600 Trajectories · ~6.03B Tokens)**: Reveals how leading VLMs autonomously turn the robot into a measuring instrument—using controlled motion, visual alignment, and active physical references—while uncovering a persistent gap between metric understanding and execution.
- **Unified Multi-Robot & Metric-Scaled Asset Framework**: Built on **Isaac Sim 6.0.1 / Isaac Lab 3.0** and **cuRobo**, featuring an `OBJ → USD` asset pipeline that generates simulation-ready assets with prescribed physical dimensions from image-derived meshes, unified control across **6 robot platforms**, fixed evaluation sets, multi-node campaign scheduling, and interactive trajectory replay.

### Comparison with Existing Benchmarks

| Benchmark | Paradigm | QA Protocol | Numeric Goal | Paired Context |
| :--- | :--- | :---: | :---: | :---: |
| RoboSpatial-Val | Static visual reasoning | Spatial (visual) | — | — |
| SpatialRGPT-Bench | Static visual reasoning | Mixed (visual) | — | — |
| Q-Spatial Bench | Static visual reasoning | Metric (visual) | — | — |
| Metric-Bench | Static visual reasoning | Metric (visual) | — | — |
| ESI-Bench | Embodied evaluation | Spatial (active) | — | — |
| BEHAVIOR-Spatial | Embodied evaluation | Spatial (visual) | None given | ✓ |
| LIBERO / RoboSPA / VA-Bench / LIBERO-GeoMotion | Embodied evaluation | — | None given | — |
| RoboDojo-Sim / Labimus | Embodied evaluation | — | Fixed | — |
| **RoboMetriX (Ours)** | **Embodied evaluation** | **Metric (active)** | **Varied** | **✓** |

<p align="center">
  <img src="docs/images/task_design.jpg" width="90%" alt="Task design in RoboMetriX: Metric Constraints (length, angle, area, volume and constraint composition), Environment Metric Information, and Metric-Grounded Manipulation.">
</p>

---

<a id="leaderboard"></a>

## Leaderboard

We evaluate **9 frontier VLMs** spanning six model families on **Franka Panda** across all **20 tasks × 10 seeds** under both protocols (**3,600 trajectories**, ~6.03B tokens). All scores range from **0 to 100** (higher is better). Category scores are unweighted means over constituent tasks, and **Mean** weights all five categories equally:

- **GAS** — Geometric Attribute Selection (4 tasks)
- **DDC** — Distance & Displacement Control (6 tasks)
- **ARC** — Angular & Rotational Control (3 tasks)
- **SPF** — Spatial Placement & Formation (5 tasks)
- **CGM** — Composite Geometric Manipulation (2 tasks)

**Bold** denotes the highest score in each column; <u>underline</u> denotes the second highest.

### Metric-Constrained Execution

| Rank | Model | Reasoning | GAS | DDC | ARC | SPF | CGM | Mean |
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

### Embodied Metric QA

| Rank | Model | Reasoning | GAS | DDC | ARC | SPF | CGM | Mean |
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

### Cross-Platform Execution (GPT-6 Astra)

To verify transfer across robot kinematics and gripper geometries under the unified interface, we evaluate **GPT-6 Astra** (medium reasoning, 20 tasks × 10 seeds = 200 episodes per robot) across three platforms:

| Robot Platform | DoF | GAS | DDC | ARC | SPF | CGM | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UR5e** | 6-DoF | **45.00** | 50.88 | 53.82 | 55.87 | **63.72** | **53.86** |
| **Franka Panda** | 7-DoF | 30.00 | **68.45** | **61.77** | **58.75** | 46.98 | 53.19 |
| **PiPER** | 6-DoF | 32.50 | 24.08 | 25.26 | 13.04 | 18.23 | 22.62 |

<details>
<summary><b>Expand Full Per-Task Results (20 Tasks × 9 Models — Execution & QA)</b></summary>

#### Per-Task Metric-Constrained Execution Scores (10-Seed Mean)

| Cat. | Task | Astra | Sol | Terra | Luna | Opus | DeepSeek | Qwen | Kimi | Hydrogen |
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

#### Per-Task Embodied Metric QA Scores (10-Seed Mean)

| Cat. | Task | Astra | Sol | Terra | Luna | Opus | DeepSeek | Qwen | Kimi | Hydrogen |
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

## Key Findings

### 1. Frontier VLMs Spontaneously Turn the Robot into a Measuring Instrument

Analyzing 3,600 trajectories reveals three recurring active measurement strategies that models devise without explicit calibration scripts:

- **Image-Change Measurement**: Translating a wrist camera by a known displacement (Δx or Δz) and using pixel shifts or perspective magnification ratios to recover absolute length, depth, and object height.
- **Visual Alignment Measurement**: Moving or rotating the wrist camera until landmarks coincide with a repeatable image reference (e.g., aligning rod endpoints to the same pixel or rotating a rod to image vertical), then computing distances, coordinates, or angles from the differential TCP poses (ΔT = T₂ − T₁).
- **Interactive Reference Measurement**: Actively constructing physical measurement references when direct viewing is unreliable—for instance, positioning the opposite end effector as a known coordinate beacon inside the wrist camera's view, or tipping a block by 90° so its height can be gauged directly by the gripper jaw opening.

### 2. A Persistent Gap Between Metric Understanding and Execution

<p align="center">
  <img src="docs/images/qa_execution_correlation.png" width="66%" alt="Correlation between Embodied Metric QA and Metric-Constrained Execution across 9 frontier VLMs (Pearson r = 0.92, Spearman r = 0.87).">
</p>

Metric QA and Execution are strongly correlated across models (**Pearson r = 0.92**, **Spearman r = 0.87**), yet every model performs substantially worse at Execution than at QA:

- **7 of 9 VLMs** score above 30 in Metric QA, whereas **5 of 9** score below 10 in Execution.
- On 10 matched layouts of **Length Selection** and **Volume Selection**, selecting the candidate closest to GPT-6 Astra's QA estimates succeeds **10/10** times in both tasks—yet independent end-to-end execution succeeds only **2/10** and **3/10** times because the model skips systematic candidate-by-candidate measurement during manipulation.

### 3. Explicit Measurement Guidance Substantially Improves Execution

Instructing GPT-6 Astra to measure and compare all five candidates before grasping—keeping the model, tools, initial layouts, and step budgets identical across **40 matched layouts per task**—yields dramatic execution gains:

| Task (40 Matched Layouts) | Original Execution | Guided Execution | Gain | Wrong-Object Placement |
| :--- | :---: | :---: | :---: | :---: |
| **Length Selection** | 9 / 40 (22.5%) | **25 / 40 (62.5%)** | **+40.0 pp** | 8 / 40 → **1 / 40** |
| **Volume Selection** | 2 / 40 (5.0%) | **15 / 40 (37.5%)** | **+32.5 pp** | 6 / 40 → **5 / 40** |

---

<a id="task-suite"></a>

## Task Suite

<p align="center">
  <img src="docs/images/task_overview.jpg" width="100%" alt="Visual overview of all 20 RoboMetriX tasks across five categories, with yellow annotations indicating metric constraints and blue annotations showing geometric references and target regions.">
</p>

| Category | Count | Physical Quantities | Tasks |
| :--- | :---: | :--- | :--- |
| **Geometric Attribute Selection (GAS)** | 4 | Length, height, area, volume | Length selection, Height selection, Area selection, Volume selection |
| **Distance & Displacement Control (DDC)** | 6 | Linear displacement, overhang, surface clearance | Linear sliding, Drawer pulling, Object pushing, Metric overhang push, Surface-gap placement, Metric-gap placement |
| **Angular & Rotational Control (ARC)** | 3 | Rotation angle, relative heading, articulation angle | Pointer rotation, Rod-angle placement, Laptop opening |
| **Spatial Placement & Formation (SPF)** | 5 | Polar coordinates, trilateration, spacing, polygon/circle geometry | Polar placement, Two-anchor placement, Equal-spacing placement, Rectangle formation, Circular placement |
| **Composite Geometric Manipulation (CGM)** | 2 | Curved arc length, combinatorial height stacking | Arc slide, Stack to height |

<details>
<summary><b>Browse All 20 Tasks (CLI Task IDs, QA Queries, Execution Goals & Docs)</b></summary>

| Cat. | Task (`--task`) | Embodied Metric QA | Metric-Constrained Execution |
| :---: | :--- | :--- | :--- |
| GAS | [Length selection](docs/tasks/length_select/index.md) (`length_select`) | Tip-to-handle length of each of 5 screwdrivers | Put the matching screwdriver fully inside the toolbox; leave others outside |
| GAS | [Height selection](docs/tasks/metric_select/index.md) (`metric_select`) | Base-to-straw-tip height of each of 5 cups | Place the matching cup upright fully inside the red platform |
| GAS | [Area selection](docs/tasks/area_select/index.md) (`area_select`) | Top-view outer area of each of 10 plates/trays | Place the matching item opening-up inside the red region; leave others outside |
| GAS | [Volume selection](docs/tasks/volume_select/index.md) (`volume_select`) | Volume of each of 5 cuboids | Place the matching cuboid fully inside the white region; leave others outside |
| DDC | [Linear sliding](docs/tasks/slide_block/index.md) (`slide_block`) | Rail unit vector toward blue stop & initial 3D carriage top center | Slide the carriage the requested distance toward the blue stop |
| DDC | [Drawer pulling](docs/tasks/pull_drawer/index.md) (`pull_drawer`) | Outward unit direction of the drawer | Pull the drawer the requested distance from its closed position |
| DDC | [Object pushing](docs/tasks/push_object/index.md) (`push_object`) | Initial XY center of the apple | Push the apple along −X by the requested center displacement without lifting |
| DDC | [Metric overhang push](docs/tasks/metric_overhang_push/index.md) (`metric_overhang_push`) | Initial signed overhang of the board past platform edge (−X) | Push the board along −X to overhang by the requested length, flat and supported |
| DDC | [Surface-gap placement](docs/tasks/surface_gap_placement/index.md) (`surface_gap_placement`) | Side lengths of both cubes & Y coordinate of the white line | Center both cubes upright on the line with the requested surface-to-surface gap |
| DDC | [Metric-gap placement](docs/tasks/metric_gap_placement/index.md) (`metric_gap_placement`) | XY center of the fixed block | Place two bottles upright on their sides of the block at requested left/right clearances |
| ARC | [Pointer rotation](docs/tasks/rotate_pointer/index.md) (`rotate_pointer`) | XY center of the pointer pivot | Rotate the pointer clockwise from the red zero mark by the requested angle |
| ARC | [Rod-angle placement](docs/tasks/rod_angle/index.md) (`rod_angle`) | Heading of fixed gray rod (blue → red, CCW from +X) | Place the yellow rod fully inside the circle at the requested CW angle from the gray rod |
| ARC | [Laptop opening](docs/tasks/open_laptop/index.md) (`open_laptop`) | Hinge-center Y coordinate & initial screen opening angle | Open the screen to the requested angle relative to the base (0° when closed) |
| SPF | [Polar placement](docs/tasks/position_placement/index.md) (`position_placement`) | XY center of the red reference point | Place the bottle upright at the given radius and bearing (CCW from +X) |
| SPF | [Two-anchor placement](docs/tasks/two_anchor_placement/index.md) (`two_anchor_placement`) | XY centers of the red and blue markers | Place the bottle upright at both requested anchor distances on the specified side |
| SPF | [Equal-spacing placement](docs/tasks/equal_spacing/index.md) (`equal_spacing`) | XY intersection of the red and white lines | Center the first bowl at the intersection and space 4 upright bowls evenly along the arrow |
| SPF | [Rectangle formation](docs/tasks/rectangle_formation/index.md) (`rectangle_formation`) | XY intersection of the red cross | Arrange 4 upright bottles at the corners of the requested W × H rectangle |
| SPF | [Circular placement](docs/tasks/circular_placement/index.md) (`circular_placement`) | XY center of the red mark | Place 3 upright dolls around the red mark at the given radius and 3 bearings |
| CGM | [Arc slide](docs/tasks/arc_slide_block/index.md) (`arc_slide_block`) | XY center and radius of the carriage's circular path | Slide the carriage toward the blue stop by the requested arc length |
| CGM | [Stack to height](docs/tasks/stack_to_height/index.md) (`stack_to_height`) | Height of each of 6 blocks | Build a single stable tower of the requested height inside the green region |

</details>

---

<a id="framework-highlights"></a>

## Framework Highlights

- **Unified Tool-Call Interface**: Every model interacts with the simulation through three structured tools—`move_eef` (absolute Cartesian TCP pose in metres, `pitch_deg` / `roll_deg` / `yaw_deg` in degrees, normalized gripper opening in `[0, 1]`), `done` (declare execution completion), and `answer` (submit numerical QA estimates)—observing three 640×480 RGB cameras (overhead + left/right wrist) alongside real-time proprioception.
- **Physics & Motion Planning**: Built on **Isaac Sim 6.0.1 / Isaac Lab 3.0** (120 Hz physics, 30 Hz control) with **cuRobo** collision-aware joint-space trajectory planning across dual arms, workspace fixtures, and robot self-collision checks.
- **6 Supported Robot Platforms** (`configs/robots/`):

| Robot | Config | Arm DoF | Gripper Aperture |
| :--- | :--- | :---: | :---: |
| **Franka Panda** | `configs/robots/franka_panda.yml` | 7 | 0 – 80 mm |
| **UR5e** | `configs/robots/ur5e.yml` | 6 | 0 – 87.1 mm |
| **ARX-X5** | `configs/robots/x5.yml` | 6 | 0 – 88 mm |
| **PiPER** | `configs/robots/piper.yml` | 6 | 0 – 100 mm |
| **Airbot Play** | `configs/robots/airbot_play.yml` | 6 | 0 – 80 mm |
| **YAM** | `configs/robots/yam.yml` | 6 | 0 – 93.9 mm |

- **Metric-Scaled 3D Asset Pipeline** (`src/robometricx/assets_gen/`): Batch-converts OBJ meshes into aligned, collision-ready USD assets with exact specified dimensions, mass, and friction metadata—enabling size-varied task objects from a single visual source.
- **Reproducible Evaluation & Replay**: Export frozen task layouts (`scripts/export_evaluation_set.py`), run resumable multi-GPU or multi-node campaigns (`scripts/run_direct_eef_experiment.py`, `scripts/run_direct_eef_campaign.py`), compute paper-exact scores (`scripts/score_completed_experiments.py`), record HDF5 RGB-D trajectories, and inspect step-by-step HTML replays (`agent/<episode_id>/index.html`).

---

<a id="getting-started"></a>

## Getting Started

### Installation

Requires Linux, Python 3.12, a compatible NVIDIA GPU and driver, [Git LFS](https://git-lfs.com/), and [uv](https://docs.astral.sh/uv/). Follow the [environment setup guide](docs/getting-started.md#environment) to check out the pinned **Isaac Lab** (`release/3.0.0-beta2` @ `6a7acb0`) and **cuRobo** (`78fd485`) dependencies:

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

### Asset Preparation

From the repository root, download the benchmark’s `Assets/` directory (about 6.13 GB) from [Hugging Face](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets). The full 26.6 GB repository includes two optional object collections. Keep USD dependencies in their original locations and retain the [notices for each collection](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Assets#sources-and-licenses).

```bash
uvx --from huggingface_hub hf download RoboMetriX01/RoboMetriX-Assets \
  --repo-type dataset --include 'Assets/*' --local-dir .
export ROBOMETRICX_ASSETS_DIR="$PWD/Assets"
test -f "$ROBOMETRICX_ASSETS_DIR/Room/robot_lab.usd"
```

### Explore recorded trajectories

[Browse online](https://robometrix.github.io/#/explorer) or [download the evaluation archive](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data) without installing Isaac Sim. Each of the 3,600 episodes (9 models × 20 tasks × 10 seeds × 2 protocols) includes a timeline, camera frames and scores. There are 3,599 MP4s. Start with [index.json](https://huggingface.co/datasets/RoboMetriX01/RoboMetriX-Data/resolve/main/index.json) and check `has_video` before requesting a video. The replay archive excludes local HDF5 recordings and per-step RGB-D streams.

### Model Configuration

Copy the sample policy config and set `base_url`, `model`, and `api_protocol` (`responses` or `chat_completions`) for any OpenAI-compatible VLM endpoint supporting image inputs and tool calls. See the [Direct EEF guide](docs/policy-evaluation/direct-eef.md) for reasoning effort, image history, and cost tracking options.

```bash
cp configs/policies/direct_eef.yml configs/policies/direct_eef.local.yml
read -rsp 'Policy API key: ' ROBOMETRICX_POLICY_API_KEY
export ROBOMETRICX_POLICY_API_KEY
```

### Quick Start

Prefix commands with `HEADLESS=1` on headless servers, and use a dedicated `--output-dir` per run. Both commands below evaluate the exact same initial scene (`--base-seed 100`):

**Embodied Metric QA**

```bash
uv run --no-sync robometricx --task slide_block --evaluation-mode qa \
  --episodes 1 --base-seed 100 --policy-config configs/policies/direct_eef.local.yml \
  --output-dir outputs/qa --viz kit
```

**Metric-Constrained Execution**

```bash
uv run --no-sync robometricx --task slide_block --evaluation-mode original \
  --episodes 1 --base-seed 100 --policy-config configs/policies/direct_eef.local.yml \
  --output-dir outputs/original --viz kit
```

**Full 20-Task Multi-GPU Benchmark & Scoring**

```bash
# Evaluate all 20 tasks × 10 seeds (200 episodes) across 8 GPUs
# Switch robots with --robot-config configs/robots/<robot>.yml
uv run --extra direct-eef python scripts/run_direct_eef_experiment.py \
  --policy-config configs/policies/direct_eef.local.yml \
  --model gpt-4.1 --reasoning-effort medium \
  --robot-config configs/robots/franka_panda.yml --evaluation-mode original \
  --episodes 10 --base-seed 100 --gpus 0,1,2,3,4,5,6,7

# Aggregate category-balanced benchmark scores
uv run --no-sync python scripts/score_completed_experiments.py --root outputs/campaign
```

### Outputs, Replay & Scoring

- **Episode Outputs**: `results.json` records per-episode success, metric errors, and validity checks. When recording is enabled, HDF5 states/RGB-D observations and interactive web replays (`agent/<episode_id>/index.html`) are saved in the same directory.
- **Embodied Metric QA Scoring**: Each queried quantity is scored linearly from 100 down to 0 at its error cutoff (**1 cm** for length/position/distance, **1°** for angle/direction, **2 cm²** for area, **5 cm³** for volume) and averaged equally across queries. Missing or invalid numerical answers score 0 and stay in the denominator.
- **Metric-Constrained Execution Scoring**: Continuous tasks take the **minimum** metric subscore across all constraints (cutoffs: 1 cm / 1°) multiplied by the binary hard-validity indicator `V` (any violated hard constraint yields 0). Discrete selection tasks score 100 iff the target selection succeeds and all hard constraints pass.
- **Aggregation**: QA and Execution are aggregated separately by averaging 10 seeds per task, averaging tasks equally within each of the 5 categories, and averaging the 5 category means equally via [scripts/score_completed_experiments.py](scripts/score_completed_experiments.py).

---

## Documentation & Project Structure

- **Guides**: [Getting Started](docs/getting-started.md) · [Task Reference](docs/tasks/index.md) · [Direct EEF Evaluation & Multi-Node Campaigns](docs/policy-evaluation/direct-eef.md) · [Metric-Scaled OBJ → USD Pipeline](src/robometricx/assets_gen/README.zh-CN.md)
- **Repository Layout**:
  - `configs/` — Task definitions, object sets, scene settings, camera presets, policy templates, and 6 robot platform configs.
  - `src/robometricx/tasks/` — Implementations and registry for all 20 parameterized tasks.
  - `src/robometricx/assets_gen/` — Batch OBJ-to-USD asset conversion with prescribed physical dimensions and collision geometry.
  - `scripts/` — Scene preview, expert demonstration collection, HDF5 inspection/replay, fixed evaluation-set export, multi-GPU/multi-node runners, and campaign scoring.

## Citation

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

## License

This codebase is released under the [MIT License](LICENSE).
