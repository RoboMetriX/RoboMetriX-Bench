# 滑动滑块

## 最大步数

1200

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 朝蓝色端挡的目标位移 | 5–20 | cm |
| 位移与 QA 位置容差 | 0.100 | cm |
| QA 方向角容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Slide the orange-red carriage {target_displacement_cm} cm from its initial position toward the blue end stop along the rail. Allowed displacement error: {tolerance_cm} cm. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将橙红色滑块从初始位置沿轨道向蓝色端挡移动 {target_displacement_cm} cm。允许的位移误差为 {tolerance_cm} cm。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Slide the orange-red carriage {target_displacement_cm} cm from its initial position toward the blue end stop along the rail. Allowed displacement error: {tolerance_cm} cm. Rulers run alongside the rail. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将橙红色滑块从初始位置沿轨道向蓝色端挡移动 {target_displacement_cm} cm。允许的位移误差为 {tolerance_cm} cm。滑轨旁设有直尺。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the direction along the rail toward the blue end stop as an environment XYZ unit vector. Then report the initial environment XYZ position of the center of the carriage's main rectangular top face. Direction error must not exceed {qa_direction_tolerance_deg} degrees and position error {qa_position_tolerance_cm} cm; both must pass. Submit both using answer.
        ```

    === "中文翻译"

        ```text
        将沿轨道朝向蓝色端挡的方向表示为环境 XYZ 单位向量。再报告滑块主体矩形顶板上表面中心的初始环境 XYZ 坐标。方向误差不得超过 {qa_direction_tolerance_deg} 度，位置误差不得超过 {qa_position_tolerance_cm} cm，两项均须通过。使用 answer 一次提交两项答案。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The rail, end stops and carriage are excluded from planning collisions.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。导轨、端挡和滑块不参与规划碰撞检查。
    ```

## QA 问题与回答格式

朝蓝色端挡的环境单位方向向量，以及初始滑块顶板上表面中心的环境 XYZ 坐标（cm），分别是多少？

```json
{
  "answers": {
    "direction_x": 0.600,
    "direction_y": -0.800,
    "direction_z": 0.000,
    "initial_x_cm": 5.000,
    "initial_y_cm": 4.000,
    "initial_z_cm": 80.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| — | 无。 |

## 操作误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 位移误差 | `e = abs((q₀ − q) − 目标位移)`。`q₀`、`q` 为初始和当前关节位置，`q₀ − q` 为朝蓝色端挡的净位移 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 滑块位移 | `e ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | 按 `(e, S)` 节点 `(0, 100)`、`(0.5, 75)`、`(1, 40)`、`(2, 0)` 分段线性插值；`e` 以 cm 计，`e ≥ 2 cm` 得 0 分 | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 滑动方向误差 | `eθ = acos((u · t) / ‖u‖₂)`，取角度值。`u` 为回答向量，`t` 为朝蓝色端挡的单位向量。零向量按 180° 计 | ° |
| 顶板中心位置误差 | `eₚ = ‖回答 XYZ − 初始上表面中心 XYZ‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 滑动方向 | `eθ ≤ 0.500°` |
| 顶板中心位置 | `eₚ ≤ 0.100 cm`（数值余量 0.000001 cm） |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 方向得分 | `sθ = 100 / (1 + eθ / 0.500)`，`eθ` 以度计；回答零向量得 0 分 | 0–100 |
| 位置得分 | `sₚ = 100 / (1 + eₚ / 0.100)`，`eₚ` 以 cm 计 | 0–100 |
| 总分 | `S = 0.5 × sθ + 0.5 × sₚ` | 0–100 |
