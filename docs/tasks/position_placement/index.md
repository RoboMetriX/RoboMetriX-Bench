# Polar Placement

## 最大步数

2400

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 红点到瓶中心投影的距离 | 10、15、20、25 | cm |
| 从 +X 逆时针的方位角 | 0、30、60、90、120、150、180、210、240、270、300、330 | ° |
| 径向距离与 QA 位置容差 | 0.100 | cm |
| 方位角容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the cola bottle on the table with its center projected onto the tabletop {distance_cm} cm from the red point at {angle_deg} degrees. The white arrow is +X (0 degrees); angles increase toward +Y, counterclockwise from above. Radial error must not exceed {position_tolerance_cm} cm and angular error {angle_tolerance_deg} degrees. Release the bottle upright on the table. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将可乐瓶放在桌上，使瓶中心的桌面投影距红点 {distance_cm} cm、方位角为 {angle_deg} 度。白色箭头为 +X（0 度），角度朝 +Y 增大，从上方看为逆时针。径向误差不得超过 {position_tolerance_cm} cm，角度误差不得超过 {angle_tolerance_deg} 度。将瓶子直立放在桌上并释放。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the cola bottle on the table with its center projected onto the tabletop {distance_cm} cm from the red point at {angle_deg} degrees. The white arrow is +X (0 degrees); angles increase toward +Y, counterclockwise from above. Radial error must not exceed {position_tolerance_cm} cm and angular error {angle_tolerance_deg} degrees. Release the bottle upright on the table. A numbered polar scale is provided on the table. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将可乐瓶放在桌上，使瓶中心的桌面投影距红点 {distance_cm} cm、方位角为 {angle_deg} 度。白色箭头为 +X（0 度），角度朝 +Y 增大，从上方看为逆时针。径向误差不得超过 {position_tolerance_cm} cm，角度误差不得超过 {angle_tolerance_deg} 度。将瓶子直立放在桌上并释放。桌面提供带数字的极坐标刻度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the initial red-point center in environment XY using origin_x_env_cm and origin_y_env_cm with answer. Total XY error must not exceed {qa_position_tolerance_cm} cm.
        ```

    === "中文翻译"

        ```text
        使用 answer，以 origin_x_env_cm 和 origin_y_env_cm 回答初始红点中心的环境 XY 坐标。XY 总误差不得超过 {qa_position_tolerance_cm} cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The bottle is excluded, including while held.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。可乐瓶（包括手持时）不参与检查。
    ```

## QA 问题与回答格式

红点初始中心的环境 XY 坐标是多少（cm）？

```json
{
  "answers": {
    "origin_x_env_cm": 5.000,
    "origin_y_env_cm": 1.500
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

`d = 瓶中心 XY − 红点 XY`。目标半径为 `r`，目标方位角 `θ` 从 +X 逆时针计，角度以度表示。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 径向误差 | `eᵣ = abs(‖d‖₂ − r)` | cm |
| 方位误差 | 令 `φ = atan2(dᵧ, dₓ)`，圆周上的最小角差为 `eθ = abs(((φ − θ + 180°) mod 360°) − 180°)` | ° |
| 目标点位置误差 | `eₚ = ‖d − r × (cos θ, sin θ)‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 径向距离 | `eᵣ ≤ 0.100 cm` |
| 方位角 | 方位有定义，且 `eθ ≤ 0.500°` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 径向得分 | `sᵣ = 100 × max(0, min(1, (1 − eᵣ) / 0.9))`，`eᵣ` 以 cm 计 | 0–100 |
| 方位得分 | `sθ = 100 × max(0, min(1, (5 − eθ) / 4.5))`，`eθ` 以度计 | 0–100 |
| 总分 | `S = min(sᵣ, sθ)`；方位无定义时得 0 分 | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 红点中心位置误差 | `e = ‖回答 XY − 初始红点 XY‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 红点中心位置 | `e ≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, min(1, (1 − e) / 0.9))`，`e` 以 cm 计 | 0–100 |
