# 表面净间隙放置

## 最大步数

2400

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 左瓶与木块的净间隙 | 4–10 | cm |
| 木块与右瓶的净间隙 | 4–10 | cm |
| 净间隙与偏线容差 | 0.100 | cm |
| QA 位置容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the two shampoo bottles on opposite sides of the fixed wooden block along the white line, keeping the initially left bottle on the left and the initially right bottle on the right. Align each bottle’s bottom center with the white line. Measured along the white line, leave a clear gap of {left_gap_cm} cm between the facing surfaces of the left bottle and the wooden block, and {right_gap_cm} cm between the facing surfaces of the wooden block and the right bottle. These are surface-to-surface gaps, not center-to-center distances. Allowed errors: {tolerance_cm} cm for each gap and {line_tolerance_cm} cm for alignment with the white line. Keep both bottles upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将两个洗发水瓶分别放在固定木块的左右两侧：初始位于左侧的瓶子仍放在左侧，初始位于右侧的瓶子仍放在右侧。使每个瓶子的底面中心对齐白线。沿白线方向测量，左瓶与木块相对表面之间的净间隙应为 {left_gap_cm} cm，木块与右瓶相对表面之间的净间隙应为 {right_gap_cm} cm。这里指表面之间的间隙，而非中心之间的距离。每侧间隙的允许误差为 {tolerance_cm} cm，底面中心偏离白线的允许误差为 {line_tolerance_cm} cm。两个瓶子保持直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the two shampoo bottles on opposite sides of the fixed wooden block along the white line, keeping the initially left bottle on the left and the initially right bottle on the right. Align each bottle’s bottom center with the white line. Measured along the white line, leave a clear gap of {left_gap_cm} cm between the facing surfaces of the left bottle and the wooden block, and {right_gap_cm} cm between the facing surfaces of the wooden block and the right bottle. These are surface-to-surface gaps, not center-to-center distances. Allowed errors: {tolerance_cm} cm for each gap and {line_tolerance_cm} cm for alignment with the white line. Keep both bottles upright. A ruler runs alongside the white line. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将两个洗发水瓶分别放在固定木块的左右两侧：初始位于左侧的瓶子仍放在左侧，初始位于右侧的瓶子仍放在右侧。使每个瓶子的底面中心对齐白线。沿白线方向测量，左瓶与木块相对表面之间的净间隙应为 {left_gap_cm} cm，木块与右瓶相对表面之间的净间隙应为 {right_gap_cm} cm。这里指表面之间的间隙，而非中心之间的距离。每侧间隙的允许误差为 {tolerance_cm} cm，底面中心偏离白线的允许误差为 {line_tolerance_cm} cm。两个瓶子保持直立。白线旁设有直尺。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the center of the fixed wooden block in environment XY. Planar error must not exceed {qa_tolerance_cm} cm. Submit reference_x_cm and reference_y_cm using answer.
        ```

    === "中文翻译"

        ```text
        报告固定木块中心的环境 XY 坐标。平面误差不得超过 {qa_tolerance_cm} cm。使用 answer 提交 reference_x_cm 和 reference_y_cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed reference block is included in planning collisions. Shampoo bottles, including held bottles, are excluded.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定参考木块参与规划碰撞检查。洗发水瓶（包括已抓持的洗发水瓶）不参与检查。
    ```

## QA 问题与回答格式

固定木块中心位于环境 XY 的什么位置（cm）？

```json
{
  "answers": {
    "reference_x_cm": 0.000,
    "reference_y_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 各待摆放物体 | `upright`：物体局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。 |

## 操作误差与成功条件

沿环境 X 轴投影当前碰撞外形，左净距 `g左 = 木块最小 X − 左瓶最大 X`，右净距 `g右 = 右瓶最小 X − 木块最大 X`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 左右净距误差 | 每侧分别计算 `e间隙 = abs(该侧净距 − 该侧目标净距)` | cm |
| 左右偏线误差 | 每瓶分别计算 `e线 = abs(瓶底面中心 Y − 白线 Y)` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 表面净距 | 左右两侧均满足 `e间隙 ≤ 0.100 cm` |
| 沿白线对齐 | 两个瓶子均满足 `e线 ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单项误差得分 | `s(e) = 100 × max(0, 1 − e / 0.400)`，`e` 以 cm 计 | 0–100 |
| 净距得分 `s间隙` | 左右两侧净距误差得分的平均值 | 0–100 |
| 对齐得分 `s线` | 左右两瓶偏线误差得分的平均值 | 0–100 |
| 总分 | `S = 0.6875 × s间隙 + 0.3125 × s线` | 0–100 |

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 木块中心位置误差 | `e = ‖回答 XY − 木块中心 XY‖₂` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 木块中心位置 | `e ≤ 0.100 cm`（数值余量 0.0001 cm） |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 | `S = 100 / (1 + e / 0.100)`，`e` 以 cm 计 | 0–100 |
