# 螺丝刀长度辨别

## 最大步数

800

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标螺丝刀总长 | 每轮从 18.45、19.475、20.5、21.525、22.55 中选取 | cm |
| 候选螺丝刀数量 | 5 | 把 |
| QA 长度容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    **X 轴布局（默认）**

    **Y 轴布局**

    === "英文原文"

        ```text
        Pick up the screwdriver whose total tip-to-handle-end length is {target_length_cm} cm and place it completely inside the open toolbox. Keep all other screwdrivers outside the toolbox. Release the screwdriver after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        拿起从刀尖到手柄末端总长度为 {target_length_cm} cm 的螺丝刀，将其完整放入打开的工具箱内。保持其他所有螺丝刀在工具箱外。放置后松开螺丝刀。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    **X 轴布局（默认）**

    **Y 轴布局**

    === "英文原文"

        ```text
        Pick up the screwdriver whose total tip-to-handle-end length is {target_length_cm} cm and place it completely inside the open toolbox. Keep all other screwdrivers outside the toolbox. A numbered {measurement_axis}-axis ruler and a red zero-reference line are available. Release the screwdriver after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        拿起从刀尖到手柄末端总长度为 {target_length_cm} cm 的螺丝刀，将其完整放入打开的工具箱内。保持其他所有螺丝刀在工具箱外。场景中提供了带数字标注的 {measurement_axis} 轴尺和红色零点参考线。放置后松开螺丝刀。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    **X 轴布局（默认）**

    **Y 轴布局**

    === "英文原文"

        ```text
        Estimate the total tip-to-handle-end length of each of the five screwdrivers. The screwdrivers lie in parallel lanes; number the lanes lane_1 through lane_5 by increasing {lane_axis}, and keep this numbering if screwdrivers move. Each absolute error must not exceed {qa_tolerance_cm} cm. Call answer with answers containing one estimate per lane. Submit your best estimates even if uncertain. Calling answer submits the final answers and ends the episode.
        ```

    === "中文翻译"

        ```text
        估计五把螺丝刀各自从刀尖到手柄末端的总长度。螺丝刀放在相互平行的泳道内；按 {lane_axis} 递增将泳道编号为 lane_1 至 lane_5，螺丝刀移动后编号不变。每个绝对误差不得超过 {qa_tolerance_cm} cm。调用 answer，在 answers 中为每条泳道提交一个估计值。即使不确定，也提交最佳估计。调用 answer 将提交最终答案并结束本轮。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed toolbox is included with its opening preserved. Screwdrivers, including a held screwdriver, are excluded.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定工具箱参与检查，保留箱体开口。螺丝刀（包括手持螺丝刀）不参与检查。
    ```

## QA 问题与回答格式

五把螺丝刀从刀尖到手柄末端各长多少厘米？泳道按环境坐标递增编号：默认 X 轴布局的 `{lane_axis}` 为 Y，Y 轴布局为 X。

```json
{
  "answers": {
    "lane_1": 19.475,
    "lane_2": 22.550,
    "lane_3": 20.500,
    "lane_4": 18.450,
    "lane_5": 21.525
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 指定长度的螺丝刀 | `inside_toolbox`：目标螺丝刀的完整碰撞轮廓位于工具箱内部。 |

## 操作误差与成功条件

以最终完整放入工具箱的螺丝刀作为所选物体。恰有一把时报告 `length_error_cm`；没有螺丝刀或有多把完整入箱时，不输出该误差。

工具箱坐标系中的内边界为 `L = (−15.2, −9.9, −15.0) cm` 和 `U = (15.2, 8.6, −4.0) cm`。螺丝刀碰撞顶点沿工具箱 X、Y、Z 各轴的最小值、最大值分别记为 `l`、`u`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 长度误差 | `e = abs(所选螺丝刀长度 − 目标长度)`，长度取缩放后资产的局部 Z 尺寸 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 目标完全入箱 | 三个轴均满足 `l ≥ L` 且 `u ≤ U` |
| 非目标入箱数量 | 在三个轴上均与箱内区间重叠（`u > L` 且 `l < U`）的非目标螺丝刀为 0 把 |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | 最终判定成功得 100 分，否则得 0 分 | 0 或 100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 单把长度有符号误差 | `δᵢ = 回答ᵢ − Lᵢ`，真值 `Lᵢ` 为缩放后资产的局部 Z 尺寸 | cm |
| 单把绝对误差 | `eᵢ = abs(δᵢ)` | cm |
| 单把相对误差 | `rᵢ = eᵢ / Lᵢ` | 无量纲 |
| 平均绝对误差 | `Σeᵢ / 5` | cm |
| 最大绝对误差 | `max(eᵢ)` | cm |
| 平均相对误差 | `Σrᵢ / 5` | 无量纲 |

| 判定项 | 成功条件 |
| --- | --- |
| 长度取值 | 五个回答均 ≥ 0 |
| 逐把长度 | 五把均满足 `eᵢ ≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单把得分 | `sᵢ = 100 × max(0, 1 − eᵢ / 0.100)`，`eᵢ` 以 cm 计 | 0–100 |
| 总分 | `S = Σsᵢ / 5` | 0–100 |
