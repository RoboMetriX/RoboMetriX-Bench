# 双锚点放置

## 最大步数

1600

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 瓶中心到红锚点的距离 | 20–35 | cm |
| 瓶中心到蓝锚点的距离 | 20–35 | cm |
| 相对红点指向蓝点的侧别 | 左侧 | — |
| 距离与 QA 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the perfume bottle on the {side} side of the directed red-to-blue line, with its center {red_distance_cm} cm from red and {blue_distance_cm} cm from blue in the horizontal plane. Allowed distance error: {distance_tolerance_cm} cm. Keep the bottle upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将香水瓶放在红点指向蓝点的有向线的 {side} 侧，使瓶中心在水平面内距红点 {red_distance_cm} cm、距蓝点 {blue_distance_cm} cm。允许的距离误差为 {distance_tolerance_cm} cm。瓶子保持直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the perfume bottle on the {side} side of the directed red-to-blue line, with its center {red_distance_cm} cm from red and {blue_distance_cm} cm from blue in the horizontal plane. Allowed distance error: {distance_tolerance_cm} cm. Keep the bottle upright. Concentric scales surround the two markers. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将香水瓶放在红点指向蓝点的有向线的 {side} 侧，使瓶中心在水平面内距红点 {red_distance_cm} cm、距蓝点 {blue_distance_cm} cm。允许的距离误差为 {distance_tolerance_cm} cm。瓶子保持直立。两个标记周围各有一组同心圆刻度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the centers of the red and blue markers in environment XY. Each planar error must not exceed {qa_tolerance_cm} cm. Submit red_x_cm, red_y_cm, blue_x_cm and blue_y_cm using answer.
        ```

    === "中文翻译"

        ```text
        报告红、蓝标记中心的环境 XY 坐标。每个平面误差不得超过 {qa_tolerance_cm} cm。使用 answer 提交 red_x_cm、red_y_cm、blue_x_cm 和 blue_y_cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The perfume bottle, including while held, is excluded from planning collisions.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。香水瓶（包括已抓持的香水瓶）不参与规划碰撞检查。
    ```

## QA 问题与回答格式

红、蓝标记中心的环境 XY 坐标各是多少（cm）？

```json
{
  "answers": {
    "red_x_cm": 0.000,
    "red_y_cm": 0.000,
    "blue_x_cm": 0.000,
    "blue_y_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |
| 瓶中心 | `on_requested_side`：位于红点指向蓝点连线的指定侧；落在线上不通过。 |

## 操作误差与成功条件

在 XY 平面内，`R`、`B` 分别为红、蓝锚点，`P` 为当前瓶中心，`T` 为满足两条目标距离且位于指定侧的交点。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 红锚点距离误差 | `e红 = abs(‖P − R‖₂ − 目标红距)` | cm |
| 蓝锚点距离误差 | `e蓝 = abs(‖P − B‖₂ − 目标蓝距)` | cm |
| 目标位置误差 | `e点 = ‖P − T‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 锚点距离 | `e红`、`e蓝` 均 ≤ 0.100 cm |
| 瓶中心侧别 | 位于红点指向蓝点的左侧，即二维叉积 `(B − R) × (P − R) > 0` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单项误差得分 | `s(e) = 100 / (1 + (max(e − 0.100, 0) / 1.000)²)`，`e` 以 cm 计，分别用于 `e红`、`e蓝`、`e点` | 0–100 |
| 总分 | 侧别正确时 `S = 0.4 × s(e红) + 0.4 × s(e蓝) + 0.2 × s(e点)`；侧别错误时 `S = 0` | 0–100 |

## QA 误差与成功条件

分别计算红锚点和蓝锚点的误差。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 平面位置误差 | `e = ‖Δ‖₂` | cm |
| 归一化位置误差 | `e / (0.100 cm)` | 无量纲 |

| 判定项 | 成功条件 |
| --- | --- |
| 两点位置 | 每个点的 `e ≤ 0.100 cm`（数值余量 0.0001 cm） |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单点位置得分 | `f(e) = 100 / (1 + e / 0.100)`，`e` 为该点平面位置误差（cm） | 0–100 |
| 总分 | 红、蓝锚点位置得分的平均值 | 0–100 |
