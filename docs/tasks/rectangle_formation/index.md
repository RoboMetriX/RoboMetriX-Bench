# 矩形排列

## 最大步数

3600

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 矩形宽度（沿 +X） | 20–30，整数 | cm |
| 矩形高度（沿 +Y） | 14–18，整数 | cm |
| 四个顶点所在区域的 X 范围 | −30 至 18 | cm |
| 四个顶点所在区域的 Y 范围 | −1 至 18 | cm |
| 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Arrange the four bottles into an axis-aligned rectangle {width_cm} cm along environment +X and {height_cm} cm along +Y, starting at the red cross (minimum X, minimum Y). Use each bottle's projected geometric center as a vertex, within {position_tolerance_cm} cm of its target. Keep all four bottles upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将四个瓶子排列成与坐标轴对齐的矩形：沿环境 +X 为 {width_cm} cm，沿 +Y 为 {height_cm} cm，以红色十字作为最小 X、最小 Y 顶点。各瓶子的几何中心投影分别作为顶点，与对应目标的距离不得超过 {position_tolerance_cm} cm。保持四个瓶子直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Arrange the four bottles into an axis-aligned rectangle {width_cm} cm along environment +X and {height_cm} cm along +Y, starting at the red cross (minimum X, minimum Y). Numbered rulers run along +X and +Y from the red cross. Use each bottle's projected geometric center as a vertex, within {position_tolerance_cm} cm of its target. Keep all four bottles upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将四个瓶子排列成与坐标轴对齐的矩形：沿环境 +X 为 {width_cm} cm，沿 +Y 为 {height_cm} cm，以红色十字作为最小 X、最小 Y 顶点。从红色十字起沿 +X 和 +Y 设有带数字的标尺。各瓶子的几何中心投影分别作为顶点，与对应目标的距离不得超过 {position_tolerance_cm} cm。保持四个瓶子直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the red cross intersection in environment X and Y. Submit anchor_x_env_cm and anchor_y_env_cm using answer; planar error must not exceed {qa_position_tolerance_cm} cm.
        ```

    === "中文翻译"

        ```text
        估计红色十字交点在环境坐标系中的 X、Y 坐标。使用 answer 提交 anchor_x_env_cm 和 anchor_y_env_cm；平面误差不得超过 {qa_position_tolerance_cm} cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: All four bottles are excluded from collision checking, including any held bottle.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。四个瓶子全部不参与碰撞检查，包括夹持的瓶子。
    ```

## QA 问题与回答格式

红色十字交点的环境 XY 坐标是多少（cm）？

```json
{
  "answers": {
    "anchor_x_env_cm": 0.000,
    "anchor_y_env_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

将四个瓶中心的 XY 投影 `pᵢ` 与四个目标顶点 `tⱼ` 一一匹配，选取使总距离 `Σᵢ ‖pᵢ − tπ(i)‖₂` 最小的匹配 `π`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 各瓶位置绝对误差 `{物体名}_position_error_cm` | `eᵢ = ‖pᵢ − tπ(i)‖₂`，每瓶分别记录 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 顶点位置 | 四个顶点各对应一瓶，且每瓶 `eᵢ ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

`score` 为四个物体位置绝对误差得分的平均值，成功状态按上表判定。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单瓶得分 | `sᵢ = 100 × clamp((1 − eᵢ) / 0.9, 0, 1)`，`eᵢ` 以 cm 计；≤0.100 cm 得满分，≥1 cm 得0分 | 0–100 |
| 总分 `score` | `S = (s₁ + s₂ + s₃ + s₄) / 4` | 0–100 |

辅助进度 `progress = n / 4`，其中 `n` 为一一匹配后位置误差 ≤0.100 cm 的瓶子数。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 交点位置绝对误差 `position_error_cm` | `e` 为回答的 XY 坐标到红色十字交点 XY 坐标的欧氏距离 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 红色十字交点位置 | `e ≤ 0.100 cm` |

### QA 评分

`score` 按红色十字交点的平面位置误差计算。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((1 − e) / 0.9, 0, 1)`，`e` 以 cm 计；≤0.100 cm 得满分，≥1 cm 得0分 | 0–100 |

辅助进度 `progress` 在回答满足成功条件时为1，否则为0。
