# 双物体表面间隙放置

## 最大步数

2400

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标表面间隙 | 3–10，整数 | cm |
| 初始表面间隙 | 3–16，与目标至少相差 2 | cm |
| 魔方边长 | 5.7 | cm |
| 白线长度 | 60 | cm |
| 白线环境 Y 坐标 | 9–15 | cm |
| 间隙、偏线与 QA 长度容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Move both Rubik's cubes from their initial positions off the white line and place them side by side along the white line so the gap between their facing surfaces is {target_gap_cm} cm. The gap is the surface-to-surface distance, not the distance between their centres. Place both centres on the line. Either cube may be on the left; the pair may move along the line. Allowed errors: {tolerance_cm} cm for the gap and {line_tolerance_cm} cm for each centre's distance from the line. Keep both cubes upright. Release both cubes after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将两个魔方从白线外的初始位置搬到白线上，并排放置，使相邻表面之间的间隙为 {target_gap_cm} cm。间隙指表面到表面的距离，而非中心之间的距离。两个中心均放在白线上。任一魔方均可在左侧，整对物体可沿线平移。允许的间隙误差为 {tolerance_cm} cm，每个中心偏离白线的允许误差为 {line_tolerance_cm} cm。两个魔方保持直立。放置后松开两个魔方。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Move both Rubik's cubes from their initial positions off the white line and place them side by side along the white line so the gap between their facing surfaces is {target_gap_cm} cm. The gap is the surface-to-surface distance, not the distance between their centres. A numbered X-axis ruler is available beside the line. Place both centres on the line. Either cube may be on the left; the pair may move along the line. Allowed errors: {tolerance_cm} cm for the gap and {line_tolerance_cm} cm for each centre's distance from the line. Keep both cubes upright. Release both cubes after placement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将两个魔方从白线外的初始位置搬到白线上，并排放置，使相邻表面之间的间隙为 {target_gap_cm} cm。间隙指表面到表面的距离，而非中心之间的距离。白线旁提供了带数字标注的 X 轴尺。两个中心均放在白线上。任一魔方均可在左侧，整对物体可沿线平移。允许的间隙误差为 {tolerance_cm} cm，每个中心偏离白线的允许误差为 {line_tolerance_cm} cm。两个魔方保持直立。放置后松开两个魔方。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the edge length of each Rubik's cube and the Y coordinate of the white line, which runs parallel to X. Number the cubes 1 and 2 by increasing initial centre X, breaking ties by increasing Y; keep this numbering if cubes move. Each absolute error must not exceed {qa_tolerance_cm} cm. Submit cube_1_edge_cm, cube_2_edge_cm and line_y_env_cm using answer.
        ```

    === "中文翻译"

        ```text
        报告每个魔方的边长，以及与 X 轴平行的白线的 Y 坐标。按初始中心 X 递增将魔方编号为 1 和 2，X 相同时按 Y 递增；魔方移动后编号不变。每个绝对误差不得超过 {qa_tolerance_cm} cm。使用 answer 提交 cube_1_edge_cm、cube_2_edge_cm 和 line_y_env_cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: Both Rubik's cubes are excluded, including a held cube.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。两个魔方（包括手持魔方）不参与检查。
    ```

## QA 问题与回答格式

两个魔方的边长各是多少厘米？白线的环境 Y 坐标是多少厘米？魔方按初始中心环境 X 递增编号。

```json
{
  "answers": {
    "cube_1_edge_cm": 5.700,
    "cube_2_edge_cm": 5.700,
    "line_y_env_cm": 13.392
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 两个物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

`A`、`B` 为两个魔方的三维有向包围盒。两个魔方分别报告中心到白线的偏线误差。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 表面间隙误差 | 两包围盒的最短距离 `g = min₍ₐ∈A, b∈B₎ ‖a − b‖₂`，`e间隙 = abs(g − 目标间隙)` | cm |
| 魔方 1 偏线误差 | `e₁ = abs(中心 Y₁ − 白线 Y)` | cm |
| 魔方 2 偏线误差 | `e₂ = abs(中心 Y₂ − 白线 Y)` | cm |

操作结果的误差字段为 `gap_error_cm`、`rubik_cube_a_lateral_error_cm` 和 `rubik_cube_b_lateral_error_cm`。

| 判定项 | 成功条件 |
| --- | --- |
| 表面间隙 | `e间隙 ≤ 0.100 cm` |
| 两个魔方的偏线 | `e₁ ≤ 0.100 cm` 且 `e₂ ≤ 0.100 cm` |

连续 10 个验证步均满足这两项条件，且最终仍满足时判定成功。

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 间隙得分 | `s间隙 = max(0, 1 − e间隙 / 0.100)`，误差以 cm 计 | 0–1 |
| 单个魔方偏线得分 | `sᵢ = max(0, 1 − eᵢ / 0.100)`，误差以 cm 计 | 0–1 |
| 偏线得分 | `s线 = min(s₁, s₂)` | 0–1 |
| 总分 | `S = 100 × (0.5 × s间隙 + 0.5 × s线)`，使用最终误差 | 0–100 |

误差恰好为 1 mm 时，对应项得 0 分但仍满足成功阈值。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 单个魔方边长误差 | `eᵢ = abs(回答ᵢ − 魔方 i 沿 X 的尺寸)`，`i = 1、2` | cm |
| 白线位置误差 | `e线 = abs(回答 − 白线 Y)` | cm |
| 平均绝对误差 | `(e₁ + e₂ + e线) / 3` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 边长与白线位置 | 三项均 `≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单项得分 | `s = 100 × max(0, 1 − e / 0.100)`，`e` 以 cm 计 | 0–100 |
| 总分 | 三项得分的平均值 | 0–100 |

`progress` 为三项中达标项的比例。
