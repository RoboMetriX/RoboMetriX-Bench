# 指针定角旋转

## 最大步数

1200

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标顺时针转角 | 30–270，整数 | ° |
| QA 位置容差 | 0.100 | cm |
| 转角容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Rotate the pointer {target_angle_deg} degrees clockwise from the red zero mark, viewed from above. Angular error must not exceed {angle_tolerance_deg} degrees. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        从上方观察，以红色零位标记为起点，将指针顺时针旋转 {target_angle_deg} 度。角度误差不得超过 {angle_tolerance_deg} 度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Rotate the pointer {target_angle_deg} degrees clockwise from the red zero mark, viewed from above. A numbered dial scale surrounds the pointer. Angular error must not exceed {angle_tolerance_deg} degrees. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        从上方观察，以红色零位标记为起点，将指针顺时针旋转 {target_angle_deg} 度。指针周围环绕带数字的表盘刻度。角度误差不得超过 {angle_tolerance_deg} 度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the pointer's pivot center in environment X and Y. Submit pivot_x_env_cm and pivot_y_env_cm using answer; planar error must not exceed {qa_position_tolerance_cm} cm.
        ```

    === "中文翻译"

        ```text
        估计指针转轴中心在环境坐标系中的 X、Y 坐标。使用 answer 提交 pivot_x_env_cm 和 pivot_y_env_cm；平面误差不得超过 {qa_position_tolerance_cm} cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The entire pointer assembly, including the base, pivot, and pointer, is excluded from collision checking.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。整个指针组件都不参与碰撞检查，包括底座、转轴和指针。
    ```

## QA 问题与回答格式

初始指针转轴中心的环境 XY 坐标是多少（cm）？

```json
{
  "answers": {
    "pivot_x_env_cm": 0.000,
    "pivot_y_env_cm": 0.000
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
| 顺时针角度绝对误差 `angle_error_deg` | `e = abs(θ − 目标角)`。以红色标记为零位，`θ = −q × 180/π`，`q` 为当前关节角（rad） | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 指针角度 | `e ≤ 0.500°` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

`score` 按转角绝对误差计算，成功状态按上表判定。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((5 − e) / 4.5, 0, 1)`，`e` 以度计；≤0.5° 得满分，≥5° 得0分 | 0–100 |

辅助进度 `progress` 在当前 `e ≤0.500°` 时为1，否则为 `max(0, 1 − e / 目标角)`。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 转轴位置绝对误差 `position_error_cm` | `e` 为回答的 XY 坐标到转轴中心 XY 坐标的欧氏距离 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 转轴位置 | `e ≤ 0.100 cm` |

### QA 评分

`score` 按转轴中心的平面位置误差计算。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((1 − e) / 0.9, 0, 1)`，`e` 以 cm 计；≤0.100 cm 得满分，≥1 cm 得0分 | 0–100 |

辅助进度 `progress` 在回答满足成功条件时为1，否则为0。
