# 体积辨别

## 最大步数

2000

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标长方体体积 | 180、190、200、210、220 | cm³ |
| 白色区域边长 | 18 | cm |
| QA 体积容差 | 5.000 | cm³ |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Select the cuboid with a volume of {target_volume_cm3} cubic centimetres (cm^3). Place the selected cuboid fully inside the central white region. Keep all other cuboids outside the white region. Release the cuboid after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择体积为 {target_volume_cm3} 立方厘米（cm³）的长方体。将选中的长方体完整放入中央白色区域。保持其他所有长方体在白色区域外。放置后松开长方体。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Select the cuboid with a volume of {target_volume_cm3} cubic centimetres (cm^3). Numbered X and Y rulers frame the candidate area, and a vertical Z ruler is available for height measurement. Place the selected cuboid fully inside the central white region. Keep all other cuboids outside the white region. Release the cuboid after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择体积为 {target_volume_cm3} 立方厘米（cm³）的长方体。候选区域周围提供了带数字标注的 X、Y 轴尺，并提供竖直 Z 轴尺用于测量高度。将选中的长方体完整放入中央白色区域。保持其他所有长方体在白色区域外。放置后松开长方体。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the volume of every cuboid. Number the objects item_1 through item_5 by increasing initial centre X, breaking ties by increasing Y; keep this numbering if objects move. Call answer with answers containing one volume estimate for each item, in cm^3 to three decimal places. Each absolute error must not exceed {qa_tolerance_cm3} cm^3. Submit your best estimates even if uncertain. Calling answer submits the final answers and ends the episode.
        ```

    === "中文翻译"

        ```text
        估计每个长方体的体积。按初始中心 X 递增将物体编号为 item_1 至 item_5，X 相同时按 Y 递增；物体移动后编号不变。调用 answer，在 answers 中为每个物体提交一个体积估计值，单位为 cm³，保留三位小数。每件绝对误差不得超过 {qa_tolerance_cm3} cm³。即使不确定，也提交最佳估计。调用 answer 将提交最终答案并结束本轮。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: All cuboids are excluded, including a held cuboid.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。所有长方体（包括手持长方体）不参与检查。
    ```

## QA 问题与回答格式

按初始中心环境 X 从小到大编号，X 相同时按 Y 递增。五个长方体的体积各是多少（cm³）？

```json
{
  "answers": {
    "item_1": 200.000,
    "item_2": 200.000,
    "item_3": 200.000,
    "item_4": 200.000,
    "item_5": 200.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 指定体积对应的唯一目标物体 | `inside_region`：完整碰撞轮廓的 XY 投影位于目标区域内。 |

## 操作误差与成功条件

以最终水平投影完整落在白区内的物体作为所选物体。恰有一件时报告 `volume_error_cm3`；没有物体或有多件完整入区时，不输出该误差。

以白区中心为原点，目标物体碰撞网格顶点 `v` 的平面坐标为 `(xᵥ, yᵥ)`（cm）。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 体积误差 | `e = abs(所选物体体积 − 目标体积)`，体积取缩放后的长 × 宽 × 高 | cm³ |

| 判定项 | 成功条件 |
| --- | --- |
| 目标入区 | 指定体积的目标所有顶点满足 `abs(xᵥ) ≤ 9.0001 cm` 且 `abs(yᵥ) ≤ 9.0001 cm`，含 0.0001 cm 几何数值余量 |
| 非目标占区数量 | 其余四件中，碰撞网格三角面投影与白区内部重叠的物体数为 0 |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | 最终判定成功得 100 分，否则得 0 分 | 0 或 100 |

## QA 误差与成功条件

真值 `Vᵢ = 缩放后的长 × 宽 × 高`，回答值和真值均以 cm³ 计。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 单件绝对误差 | `eᵢ = abs(回答ᵢ − Vᵢ)` | cm³ |
| 平均绝对误差 | `Σeᵢ / 5` | cm³ |

| 判定项 | 成功条件 |
| --- | --- |
| 逐件体积 | 五件均满足 `eᵢ ≤ 5.000 cm³` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单件得分 | `sᵢ = 100 × max(0, 1 − eᵢ / 5)`，`eᵢ` 以 cm³ 计；误差超过 5 cm³ 得 0 分 | 0–100 |
| 总分 | `S = (s₁ + s₂ + s₃ + s₄ + s₅) / 5` | 0–100 |

误差恰好为 5 cm³ 时，该件得 0 分，仍满足成功条件。例如五件误差分别为 0、1、2、3、6 cm³，得分分别为 100、80、60、40、0，总分 56，判定失败。
