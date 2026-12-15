# 等间距放置

## 最大步数

2400

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 相邻碗底面中心距 | 14、17、20、22 | cm |
| 碗的数量 | 4 | 个 |
| 间距与位置容差 | 0.100 | cm |
| QA 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the first bowl with its bottom center at the intersection of the red and white lines. Then place the other three bowls along the white line in the arrow direction, so that all four bowls are equally spaced, with consecutive bottom centers {spacing_cm} cm apart. Allowed errors: {spacing_tolerance_cm} cm for spacing and {target_tolerance_cm} cm for position. Keep all bowls upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将第一个碗的底面中心放在红线与白线的交点上。然后沿白线箭头方向放置其余三个碗，使四个碗等间距排列，相邻底面中心相距 {spacing_cm} cm。允许的间距误差为 {spacing_tolerance_cm} cm，位置误差为 {target_tolerance_cm} cm。所有碗保持直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the first bowl with its bottom center at the intersection of the red and white lines. Then place the other three bowls along the white line in the arrow direction, so that all four bowls are equally spaced, with consecutive bottom centers {spacing_cm} cm apart. Allowed errors: {spacing_tolerance_cm} cm for spacing and {target_tolerance_cm} cm for position. Keep all bowls upright. A ruler runs alongside the white line. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将第一个碗的底面中心放在红线与白线的交点上。然后沿白线箭头方向放置其余三个碗，使四个碗等间距排列，相邻底面中心相距 {spacing_cm} cm。允许的间距误差为 {spacing_tolerance_cm} cm，位置误差为 {target_tolerance_cm} cm。所有碗保持直立。白线旁设有直尺。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the environment XY coordinates of the intersection of the red and white lines. Planar error must not exceed {qa_tolerance_cm} cm. Submit start_x_cm and start_y_cm using answer.
        ```

    === "中文翻译"

        ```text
        报告红线与白线交点的环境 XY 坐标。平面误差不得超过 {qa_tolerance_cm} cm。使用 answer 提交 start_x_cm 和 start_y_cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: Movable objects, including held objects, are excluded from planning collisions.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。可移动物体（包括已抓持的物体）不参与规划碰撞检查。
    ```

## QA 问题与回答格式

红白线交点位于环境 XY 的什么位置（cm）？

```json
{
  "answers": {
    "start_x_cm": 0.000,
    "start_y_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

将四个碗的底面中心 `pᵢ = (xᵢ, yᵢ)` 按 X 递增排序，编号 0–3。设目标间距为 `s`，红白线交点为 `(x₀, y₀)`，四个固定目标位置为 `tᵢ = (x₀ + i × s, y₀)`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 各碗位置误差 | `eᵢ = ‖pᵢ − tᵢ‖₂` | cm |
| 相邻间距有符号误差 | `δᵢ = xᵢ₊₁ − xᵢ − s`，对三对相邻碗分别计算 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 底面中心位置 | 四个碗均满足 `eᵢ ≤ 0.100 cm` |
| 相邻间距 | 三对相邻碗均满足 `abs(δᵢ) ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 位置得分 `s位置` | 四个碗的 `100 × max(0, 1 − eᵢ / 0.400)` 的平均值，`eᵢ` 以 cm 计 | 0–100 |
| 间距得分 `s间距` | 三对相邻碗的 `100 × max(0, 1 − abs(δᵢ) / 0.400)` 的平均值，`δᵢ` 以 cm 计 | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 交点位置误差 | `e = ‖回答 XY − 红白线交点 XY‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 交点位置 | `e ≤ 0.100 cm`（数值余量 0.0001 cm） |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 / (1 + e / 0.100)`，`e` 以 cm 计 | 0–100 |
