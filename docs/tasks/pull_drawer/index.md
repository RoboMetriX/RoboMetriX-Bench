# 定距拉抽屉

## 最大步数

1800

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标拉出距离 | 5–25 | cm |
| 位移与 QA 位置容差 | 0.100 | cm |
| QA 方向角容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Grasp the horizontal metal handle and pull the drawer open by {target_displacement_cm} cm from its closed position. Allowed error: ±{tolerance_cm} cm. Release the handle and preserve the drawer opening. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        抓住水平金属把手，将抽屉从关闭位置拉出 {target_displacement_cm} cm，允许误差为 ±{tolerance_cm} cm。释放把手并保持抽屉开度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Grasp the horizontal metal handle and pull the drawer open by {target_displacement_cm} cm from its closed position. Allowed error: ±{tolerance_cm} cm. A numbered ruler is provided along the outward sliding direction. Release the handle and preserve the drawer opening. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        抓住水平金属把手，将抽屉从关闭位置拉出 {target_displacement_cm} cm，允许误差为 ±{tolerance_cm} cm。沿向外滑动方向提供带数字的直尺。释放把手并保持抽屉开度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the drawer's outward pulling unit direction vector in the environment frame. Submit its X/Y/Z components using answer. Direction error must not exceed {qa_direction_tolerance_deg} degrees.
        ```

    === "中文翻译"

        ```text
        估计抽屉向外拉出的环境坐标系单位方向向量，使用 answer 提交 X/Y/Z 分量。方向误差不得超过 {qa_direction_tolerance_deg} 度。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The cabinet, drawer front and handle are excluded, including while the handle is grasped.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。柜体、抽屉前板和把手不参与检查，抓住把手时也一样。
    ```

## QA 问题与回答格式

抽屉向外拉出的环境坐标系单位方向向量是什么？

```json
{
  "answers": {
    "pull_direction_x_env": 0.000,
    "pull_direction_y_env": -1.000,
    "pull_direction_z_env": 0.000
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
| 拉出距离误差 | `e = abs((q − q₀) − 目标距离)`。`q₀`、`q` 为初始和当前滑动关节位置 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 拉出距离 | `e ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, min(1, (1 − e) / 0.9))`，`e` 以 cm 计；≤ 0.100 cm 得满分，≥ 1 cm 得 0 分 | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 拉出方向误差 | `eθ = acos((u · t) / ‖u‖₂)`，取角度值。`u` 为回答向量，`t` 为抽屉向外的真实单位向量 | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 拉出方向 | 回答向量非零，且 `eθ ≤ 0.500°` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, min(1, (5 − eθ) / 4.5))`，`eθ` 以度计；零方向向量得 0 分 | 0–100 |
