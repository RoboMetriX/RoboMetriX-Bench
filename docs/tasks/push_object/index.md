# 物体推动

## 最大步数

1200

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 推动方向 | ＋X、−X、＋Y、−Y | 环境轴 |
| 目标推动距离 | 5–20，整数 | cm |
| 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Push the apple {distance_cm} cm along environment {direction}, measured by the displacement of its geometric center projected onto the tabletop. Final position error must not exceed {position_tolerance_cm} cm. Slide it along the tabletop without lifting or carrying it. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        沿环境 {direction} 方向推动苹果 {distance_cm} cm，以苹果几何中心在桌面上的投影位移衡量。最终位置误差不得超过 {position_tolerance_cm} cm。使其沿桌面滑动，不得抬起或搬运。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Push the apple {distance_cm} cm along environment {direction}, measured by the displacement of its geometric center projected onto the tabletop. A numbered ruler runs along the push direction. Final position error must not exceed {position_tolerance_cm} cm. Slide it along the tabletop without lifting or carrying it. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        沿环境 {direction} 方向推动苹果 {distance_cm} cm，以苹果几何中心在桌面上的投影位移衡量。沿推动方向设有带数字的标尺。最终位置误差不得超过 {position_tolerance_cm} cm。使其沿桌面滑动，不得抬起或搬运。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the initial projected center of the apple in environment X and Y. Submit center_x_env_cm and center_y_env_cm using answer; planar error must not exceed {qa_position_tolerance_cm} cm.
        ```

    === "中文翻译"

        ```text
        估计苹果初始几何中心投影在环境坐标系中的 X、Y 坐标。使用 answer 提交 center_x_env_cm 和 center_y_env_cm；平面误差不得超过 {qa_position_tolerance_cm} cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The apple is excluded from collision checking, including while held.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。苹果不参与碰撞检查，夹持期间也不参与。
    ```

## QA 问题与回答格式

苹果初始几何中心投影到桌面后的环境 XY 坐标是多少（cm）？

```json
{
  "answers": {
    "center_x_env_cm": 0.000,
    "center_y_env_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| — | 无。 |

## 操作误差与成功条件

`p当前` 为物体当前中心的 XY 投影，`p目标` 为目标点的 XY 坐标。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 终点位置绝对误差 `position_error_cm` | `eₚ = ‖p当前 − p目标‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 终点位置 | `eₚ ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

操作结果记录成功状态 `success` 和辅助进度 `progress`，进度按终点位置绝对误差计算。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 辅助进度 `progress` | `max(0, 1 − eₚ / s)`，`s` 为目标推动距离，二者均以 cm 计 | 0–1 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 初始中心位置绝对误差 `position_error_cm` | `e` 为回答的 XY 坐标到初始中心 XY 坐标的欧氏距离 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 物体中心位置 | `e ≤ 0.100 cm` |

### QA 评分

QA 按初始中心的平面位置绝对误差判定，辅助进度记录是否答对。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 辅助进度 `progress` | 回答满足成功条件时为 1，否则为 0 | 0 或 1 |
