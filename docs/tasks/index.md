---
description: 选择 RoboMetricX 操作任务，了解任务目标和成功条件。
---
# 任务总览

各任务页使用默认配置的控制步预算，评测时可用 `--max-steps` 覆盖。螺丝刀长度辨别默认 X 轴布局为 800 步，Y 轴预设为 1600 步。所有任务使用 `joint` 双臂规划。

QA 通过 `answer` 提交，数值保留三位小数。长度用 cm，角度用度，面积用 cm²，体积用 cm³。

| 任务 | 目标 | 硬性指标 |
| --- | --- | --- |
| [双物体表面间隙放置](surface_gap_placement/index.md) | 将两个魔方放到白线上并满足指定表面间隙 | 各物体保持直立 |
| [圆弧滑轨滑动](arc_slide_block/index.md) | 沿圆弧移动指定弧长，或报告圆心 XY 坐标和滑块中心轨迹半径 | 无 |
| [体积辨别](volume_select/index.md) | 按体积选择长方体，或估计全部五个候选的体积 | 目标物体在区域内 |
| [面积辨别](area_select/index.md) | 按俯视外轮廓面积选择盘子或托盘，或估计全部十个候选的面积 | 目标物体在区域内 |
| [Polar Placement](position_placement/index.md) | 将可乐瓶中心投影放到相对红点指定距离和角度的桌面位置 | 保持直立 |
| [笔记本定角开盖](open_laptop/index.md) | 将屏幕打开到指定角度，误差不超过 0.5° | 无 |
| [滑动滑块](slide_block/index.md) | 将滑块从初始位置向蓝色端挡移动指定距离 | 无 |
| [螺丝刀长度辨别](length_select/index.md) | 估计各螺丝刀长度，或将指定长度的螺丝刀放进工具箱 | 目标在箱子内 |
| [定距拉抽屉](pull_drawer/index.md) | 将关闭的抽屉拉开指定距离 | 无 |
| [指针定角旋转](rotate_pointer/index.md) | 从红色零位线顺时针旋转指定角度 | 无 |
| [物体推动](push_object/index.md) | 沿桌面将苹果滑动指定距离，或报告其初始位置 | 无 |
| [木板定长悬挑](metric_overhang_push/index.md) | 推动木板，使前端超出固定平台指定距离，或估计初始有符号悬挑 | 在平台上方，保持平放 |
| [等间距放置](equal_spacing/index.md) | 沿直线按指定中心距排列相同物体 | 各物体保持直立 |
| [双锚点放置](two_anchor_placement/index.md) | 按到红、蓝两个参考点的距离和连线侧别放置香水瓶 | 保持直立 |
| [圆周放置](circular_placement/index.md) | 按给定半径和相隔 120° 的三个角度放置套娃，分别计算三个 XY 误差 | 各物体保持直立 |
| [表面净间隙放置](metric_gap_placement/index.md) | 在固定木块两侧按指定表面净距放置两个洗发水瓶 | 各物体保持直立 |
| [目标高度搭建](stack_to_height/index.md) | 自由选择积木数量，搭建指定高度的单塔 | 单塔由桌面支撑，整塔在区域内 |
| [奶茶杯高度选择](metric_select/index.md) | 按总高度选择奶茶杯，或估计每个候选杯的总高度 | 目标杯完整入区，区域仅由一个杯子占用，各杯保持直立 |
| [矩形排列](rectangle_formation/index.md) | 按指定宽高将四个瓶子放到矩形顶点 | 各物体保持直立 |
| [双杆夹角摆放](rod_angle/index.md) | 将有向短杆放入圆形区域，相对固定参考杆形成指定顺时针夹角 | 在圆内 |

姿态允许偏差为5°，区域包含按完整轮廓判断。

首次运行见[开始使用](../getting-started.md)，模型评测见 [Direct EEF Agent](../policy-evaluation/direct-eef.md)。
