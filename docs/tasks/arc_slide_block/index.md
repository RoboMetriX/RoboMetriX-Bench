# 圆弧滑轨滑动

## 最大步数

800

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标弧长 | 5–20 | cm |
| 弧长容差 | 0.100 | cm |
| QA 圆心位置容差 | 0.100 | cm |
| QA 半径容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Move the orange-red carriage {target_displacement_cm} cm from its initial position along the curved rail toward the blue end stop. Travel is measured along the arc at the carriage centre mark. Allowed travel error: ±{tolerance_cm} cm. Release the carriage after completing the movement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将橙红色滑块从初始位置沿圆弧轨道朝蓝色端挡移动 {target_displacement_cm} cm。行程以滑块中心刻线沿圆弧的弧长计。允许的行程误差为 ±{tolerance_cm} cm。移动完成后松开滑块。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Move the orange-red carriage {target_displacement_cm} cm from its initial position along the curved rail toward the blue end stop. A numbered curved ruler is available to measure arc travel using the carriage centre mark. Allowed travel error: ±{tolerance_cm} cm. Release the carriage after completing the movement. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将橙红色滑块从初始位置沿圆弧轨道朝蓝色端挡移动 {target_displacement_cm} cm。场景中提供了带数字标注的弧形尺，可结合滑块中心刻线测量弧长行程。允许的行程误差为 ±{tolerance_cm} cm。移动完成后松开滑块。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the X and Y coordinates of the circle centre and the radius of the arc traced by the orange-red carriage's centre along the curved rail, all in cm. The rail is horizontal. Allowed Euclidean XY centre error: {center_tolerance_cm} cm; allowed absolute radius error: {radius_tolerance_cm} cm. Both must pass. Call answer with answers containing center_x_env_cm, center_y_env_cm and radius_cm, each to three decimal places. Calling answer submits the final coordinates and radius and ends the episode.
        ```

    === "中文翻译"

        ```text
        报告橙红色滑块中心沿圆弧轨道运动的轨迹所在圆的圆心 X、Y 坐标及其半径，均以 cm 为单位。轨道处于水平面内。允许的圆心 XY 欧氏距离误差为 {center_tolerance_cm} cm，允许的半径绝对误差为 {radius_tolerance_cm} cm，两项都须满足。调用 answer，在 answers 中包含 center_x_env_cm、center_y_env_cm 和 radius_cm，均保留三位小数。调用 answer 将提交最终坐标和半径并结束本轮。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The curved rail, end stops and carriage are excluded from planning collisions.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。圆弧轨道、端挡和滑块不参与规划碰撞检查。
    ```

## QA 问题与回答格式

滑块中心沿圆弧运动时，轨迹所在圆的圆心 XY 坐标和半径分别是多少？坐标使用环境坐标系，坐标和半径均以 cm 为单位，保留三位小数。

回答格式示例：

```json
{
  "answers": {
    "center_x_env_cm": 3.250,
    "center_y_env_cm": -4.500,
    "radius_cm": 18.600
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
| 弧长误差 | `e = abs(R × (q₀ − q) − s)`。`R` 为轨迹半径（cm），`q₀`、`q` 为初始和当前关节角（rad），`s` 为目标弧长（cm） | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 滑动弧长 | `e ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, 1 − e / 0.100)`，`e` 为最终弧长误差（cm） | 0–100 |

## QA 误差与成功条件

`(x̂, ŷ)`、`R̂` 为报告的圆心坐标和半径，`(x, y)`、`R` 为真实值，均以 cm 计。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 圆心位置误差 | `e_C = √((x̂ − x)² + (ŷ − y)²)` | cm |
| 半径误差 | `e_R = abs(R̂ − R)` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 圆心位置 | `e_C ≤ 0.100 cm` |
| 半径 | `e_R ≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 圆心得分 | `s_C = max(0, 1 − e_C / 0.100)`，误差以 cm 计 | 0–1 |
| 半径得分 | `s_R = max(0, 1 − e_R / 0.100)`，误差以 cm 计 | 0–1 |
| 总分 | `S = 100 × (0.5 × s_C + 0.5 × s_R)` | 0–100 |

两项同时满足才判定成功。例如，圆心位置误差 0.040 cm、半径误差 0.020 cm 时得 70 分且成功；某项误差恰好为 0.100 cm 时，该项得分为 0，仍满足成功条件。
