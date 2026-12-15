# 笔记本定角开盖

## 最大步数

1800

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标开合角 | 90–120，整数 | ° |
| 初始开合角 | 20–40，整数 | ° |
| QA 铰链位置容差 | 0.100 | cm |
| 开合角容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Open the laptop screen to {target_angle_deg} degrees relative to its fixed base; closed is 0 degrees and upright is 90 degrees. Final absolute error must be at most {tolerance_deg} degrees. Release the screen and withdraw. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将笔记本屏幕打开至相对固定底座 {target_angle_deg} 度，合盖为 0 度，竖直为 90 度。最终绝对误差不得超过 {tolerance_deg} 度。释放屏幕并撤离。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Open the laptop screen to {target_angle_deg} degrees relative to its fixed base; closed is 0 degrees and upright is 90 degrees. Final absolute error must be at most {tolerance_deg} degrees. A numbered angular scale is provided beside the hinge. Release the screen and withdraw. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将笔记本屏幕打开至相对固定底座 {target_angle_deg} 度，合盖为 0 度，竖直为 90 度。最终绝对误差不得超过 {tolerance_deg} 度。铰链旁提供带数字的角度刻度。释放屏幕并撤离。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the initial hinge center Y coordinate in the environment frame and the screen's initial opening angle relative to its base. Closed is 0 degrees and upright is 90 degrees. Submit hinge_y_env_cm and initial_angle_deg with answer. Y error must be at most {qa_position_tolerance_cm} cm and angle error at most {qa_angle_tolerance_deg} degrees; both must pass.
        ```

    === "中文翻译"

        ```text
        估计初始铰链中心在环境坐标系中的 Y 坐标，以及屏幕相对底座的初始开合角。合盖为 0 度，竖直为 90 度。使用 answer 提交 hinge_y_env_cm 和 initial_angle_deg。Y 误差不得超过 {qa_position_tolerance_cm} cm，角度误差不得超过 {qa_angle_tolerance_deg} 度，两项均须通过。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed laptop base and hinged screen are excluded, including while the screen is grasped.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。笔记本底座和铰接屏幕不参与检查，抓住屏幕时也一样。
    ```

## QA 问题与回答格式

初始铰链中心的环境 Y 坐标（cm）和屏幕相对底座的初始开合角（°）各是多少？

```json
{
  "answers": {
    "hinge_y_env_cm": 2.500,
    "initial_angle_deg": 30.000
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
| 开合角误差 | `e = abs(当前铰链角 − 目标角)`，合盖时铰链角为 0° | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 开合角 | `e ≤ 0.500°` |
| 持续步数 | 连续 30 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, min(1, (5 − e) / 4.5))`，`e` 以度计；≤ 0.5° 得满分，≥ 5° 得 0 分 | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 铰链中心 Y 坐标误差 | `eᵧ = abs(回答 Y − 初始铰链中心 Y)` | cm |
| 初始开合角误差 | `eθ = abs(回答角度 − 初始开合角)` | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 铰链中心 Y 坐标 | `eᵧ ≤ 0.100 cm` |
| 初始开合角 | `eθ ≤ 0.500°` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 铰链坐标得分 | `sᵧ = 100 × max(0, min(1, (1 − eᵧ) / 0.9))`，`eᵧ` 以 cm 计 | 0–100 |
| 初始角度得分 | `sθ = 100 × max(0, min(1, (5 − eθ) / 4.5))`，`eθ` 以度计 | 0–100 |
| 总分 | `S = min(sᵧ, sθ)` | 0–100 |
