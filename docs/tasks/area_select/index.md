# 面积辨别

## 最大步数

2000

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 圆盘外轮廓面积 | 40、50、60、70、80、90 | cm² |
| 托盘外轮廓面积 | 45、65、85、100 | cm² |
| 红色区域边长 | 18 | cm |
| QA 面积容差 | 2.000 | cm² |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Select the plate or tray whose top-view outer silhouette, including its rim, has an area of {target_area_cm2} square centimetres (cm^2). Each candidate rests on a small fixed support. Place the selected object fully inside the central red region with its opening facing upward. Keep all other plates and trays outside the red region. Release the object after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择俯视外轮廓面积（包含盘沿）为 {target_area_cm2} 平方厘米（cm²）的盘子或托盘。每个候选物体放在一个小型固定支撑台上。将选中的物体完整放入中央红色区域，开口朝上。保持其他所有盘子和托盘在红色区域外。放置后松开物体。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Select the plate or tray whose top-view outer silhouette, including its rim, has an area of {target_area_cm2} square centimetres (cm^2). Numbered X and Y rulers frame the candidate area. Each candidate rests on a small fixed support. Place the selected object fully inside the central red region with its opening facing upward. Keep all other plates and trays outside the red region. Release the object after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择俯视外轮廓面积（包含盘沿）为 {target_area_cm2} 平方厘米（cm²）的盘子或托盘。候选区域周围提供了带数字标注的 X、Y 轴尺。每个候选物体放在一个小型固定支撑台上。将选中的物体完整放入中央红色区域，开口朝上。保持其他所有盘子和托盘在红色区域外。放置后松开物体。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the top-view outer silhouette area, including the rim, of every plate and tray. The small fixed supports are not candidates. Number the objects item_1 through item_10 by increasing initial centre X, breaking ties by increasing Y; keep this numbering if objects move. Each absolute error must not exceed {qa_tolerance_cm2} cm^2. Call answer with answers containing one area estimate for each item. Submit your best estimates even if uncertain. Calling answer submits the final answers and ends the episode.
        ```

    === "中文翻译"

        ```text
        估计每个盘子和托盘的俯视外轮廓面积（包含盘沿）。小型固定支撑台不属于候选物体。按初始中心 X 递增将物体编号为 item_1 至 item_10，X 相同时按 Y 递增；物体移动后编号不变。每个绝对误差不得超过 {qa_tolerance_cm2} cm²。调用 answer，在 answers 中为每个物体提交一个面积估计值。即使不确定，也提交最佳估计。调用 answer 将提交最终答案并结束本轮。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed supports are included. Plates and trays, including a held item, are excluded.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定支撑台参与检查。盘子和托盘（包括手持物体）不参与检查。
    ```

## QA 问题与回答格式

按初始中心环境 X 从小到大编号，X 相同时按 Y 递增。十个盘子或托盘各自含盘沿的俯视外轮廓面积是多少（cm²）？

```json
{
  "answers": {
    "item_1": 60.000,
    "item_2": 45.000,
    "item_3": 80.000,
    "item_4": 100.000,
    "item_5": 50.000,
    "item_6": 90.000,
    "item_7": 40.000,
    "item_8": 85.000,
    "item_9": 65.000,
    "item_10": 70.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 指定面积对应的唯一目标物体 | `inside_region`：完整碰撞轮廓的 XY 投影位于目标区域内。 |

## 操作误差与成功条件

以最终水平投影完整落在红区内的物体作为所选物体。恰有一件时报告 `area_error_cm2`；没有物体或有多件完整入区时，不输出该误差。

以红区中心为原点，目标物体碰撞网格顶点 `v` 的平面坐标为 `(xᵥ, yᵥ)`（cm）。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 面积误差 | `e = abs(所选物体面积 − 目标面积)`，面积取缩放后的资产外轮廓面积 | cm² |

| 判定项 | 成功条件 |
| --- | --- |
| 目标入区 | 指定面积的目标所有顶点满足 `abs(xᵥ) ≤ 9.0001 cm` 且 `abs(yᵥ) ≤ 9.0001 cm`，含 0.0001 cm 几何数值余量 |
| 目标朝上 | 目标局部 +Z 单位轴与环境 +Z 单位轴的点积 > 0 |
| 非目标占区数量 | 其余九件中，碰撞网格三角面投影与红区内部重叠的物体数为 0 |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | 最终判定成功得 100 分，否则得 0 分 | 0 或 100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 单件面积有符号误差 | `δᵢ = 回答ᵢ − Aᵢ`，真值 `Aᵢ = 资产外轮廓面积 × X 缩放系数 × Y 缩放系数` | cm² |
| 单件绝对误差 | `eᵢ = abs(δᵢ)` | cm² |
| 平均绝对误差 | `Σeᵢ / 10` | cm² |
| 最大绝对误差 | `max(eᵢ)` | cm² |

| 判定项 | 成功条件 |
| --- | --- |
| 面积取值 | 十个回答均 ≥ 0 |
| 逐件面积 | 十件均满足 `eᵢ ≤ 2.000 cm²` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单件得分 | `sᵢ = 100 × max(0, 1 − eᵢ / 2.000)`，`eᵢ` 以 cm² 计 | 0–100 |
| 总分 | `S = Σsᵢ / 10` | 0–100 |
