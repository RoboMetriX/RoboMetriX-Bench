# 圆周放置

## 最大步数

3600

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 圆半径 | 10、15、20 | cm |
| 起始方位角 | 0、30、60、90 | ° |
| 相邻目标角间隔 | 120 | ° |
| 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the three doll centers projected onto the tabletop at radius {radius_cm} cm from the red point, at angles {angles_deg} degrees. The white arrow is +X (0 degrees); angles increase toward +Y, counterclockwise from above. Any doll may occupy any target, but each target must have exactly one doll. Each XY error must not exceed {position_tolerance_cm} cm. All dolls must rest separately on the table, upright, and be released; final yaw is unrestricted. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将三个套娃中心的桌面投影分别放在距红点 {radius_cm} cm、方位角为 {angles_deg} 度的位置。白色箭头为 +X（0 度），角度朝 +Y 增大，从上方看为逆时针。任意套娃均可对应任意目标，但每个目标必须恰有一个套娃。每个 XY 误差不得超过 {position_tolerance_cm} cm。所有套娃须分别放在桌上并释放，保持直立，最终偏航角不限。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the three doll centers projected onto the tabletop at radius {radius_cm} cm from the red point, at angles {angles_deg} degrees. The white arrow is +X (0 degrees); angles increase toward +Y, counterclockwise from above. Any doll may occupy any target, but each target must have exactly one doll. Each XY error must not exceed {position_tolerance_cm} cm. All dolls must rest separately on the table, upright, and be released; final yaw is unrestricted. A numbered polar scale is provided on the table. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将三个套娃中心的桌面投影分别放在距红点 {radius_cm} cm、方位角为 {angles_deg} 度的位置。白色箭头为 +X（0 度），角度朝 +Y 增大，从上方看为逆时针。任意套娃均可对应任意目标，但每个目标必须恰有一个套娃。每个 XY 误差不得超过 {position_tolerance_cm} cm。所有套娃须分别放在桌上并释放，保持直立，最终偏航角不限。桌面提供带数字的极坐标刻度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the initial red circle-center mark in environment XY using center_x_env_cm and center_y_env_cm with answer. Total XY error must not exceed {qa_tolerance_cm} cm. The initial doll positions do not define the circle center.
        ```

    === "中文翻译"

        ```text
        使用 answer，以 center_x_env_cm 和 center_y_env_cm 回答初始红色圆心标记的环境 XY 坐标。XY 总误差不得超过 {qa_tolerance_cm} cm。套娃初始位置不决定圆心。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: All three dolls are excluded, including a held doll.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。三个套娃（包括手持套娃）不参与检查。
    ```

## QA 问题与回答格式

初始红色圆心标记的环境 XY 坐标是多少（cm）？

```json
{
  "answers": {
    "center_x_env_cm": 2.500,
    "center_y_env_cm": -1.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

三个目标点为 `tᵢ = 圆心 XY + r × (cos θᵢ, sin θᵢ)`，其中 `r` 为目标半径，`θᵢ = 起始角 + 120° × i`，`i = 0、1、2`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 各目标点位置误差 | 将三个套娃中心的 XY 投影 `p` 与目标点一一匹配。`eᵢ = ‖pπ(i) − tᵢ‖₂`，选取使 `max(eᵢ)` 最小的匹配 `π` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 三点位置 | 三个目标点均满足 `eᵢ ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

评分函数 `placement_score(e₀, e₁, e₂, tolerance, upper)` 接收一一匹配后三个物体各自的 XY 误差，分别线性评分，再取平均：

`sᵢ = 100 × clip((upper − eᵢ) / (upper − tolerance), 0, 1)`

`score = (s₀ + s₁ + s₂) / 3`

默认 `tolerance = 0.100 cm`、`upper = 1.000 cm`。每个物体误差不超过容差得100分，达到上容差得0分，中间线性递减。成功要求三个误差全部达标，并连续保持10个验证步。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 圆心位置误差 | `e = ‖回答 XY − 初始圆心 XY‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 圆心位置 | `e ≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 × max(0, min(1, (1 − e) / 0.9))`，`e` 以 cm 计 | 0–100 |
