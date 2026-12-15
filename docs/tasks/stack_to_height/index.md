# 目标高度搭建

## 最大步数

3000

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标塔高 | 11–16，可由现有积木组合得到的整数 | cm |
| 绿色区域边长 | 12 | cm |
| 可选积木数量 | 6 | 块 |
| 塔高与单块估计高度容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Build one tower in the green region with a total height of {target_height_cm} cm measured from the tabletop. You may use any number of the available blocks, in any order. The blocks have different heights. Allowed height error: {tolerance_cm} cm. The tower must be a single stack resting on the tabletop, with every block of it fully inside the green region. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        在绿色区域内搭建一座总高 {target_height_cm} cm 的塔，高度从桌面量起。可使用任意数量的积木，堆叠顺序不限。积木高度各不相同。允许的塔高误差为 {tolerance_cm} cm。塔须为立在桌面上的单个堆叠，其中每块积木都完整位于绿色区域内。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Build one tower in the green region with a total height of {target_height_cm} cm measured from the tabletop. You may use any number of the available blocks, in any order. The blocks have different heights. A slim upright ruler with numbered centimetre markings stands beside each block. Allowed height error: {tolerance_cm} cm. The tower must be a single stack resting on the tabletop, with every block of it fully inside the green region. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        在绿色区域内搭建一座总高 {target_height_cm} cm 的塔，高度从桌面量起。可使用任意数量的积木，堆叠顺序不限。积木高度各不相同。每块积木旁都有一把带厘米数字刻度的窄竖直尺。允许的塔高误差为 {tolerance_cm} cm。塔须为立在桌面上的单个堆叠，其中每块积木都完整位于绿色区域内。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the height of each of the {block_count} blocks. Number the blocks 1 to {block_count} by increasing initial centre X, breaking ties by increasing Y; keep this numbering if blocks move. Each absolute error must not exceed {qa_tolerance_cm} cm. Submit all heights with answer, even if uncertain.
        ```

    === "中文翻译"

        ```text
        估计 {block_count} 块积木各自的高度。按初始中心 X 递增将积木编号为 1 至 {block_count}，X 相同时按 Y 递增；积木移动后编号不变。每个绝对误差不得超过 {qa_tolerance_cm} cm。即使不确定，也用 answer 提交全部高度。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: Blocks, including held blocks and the built tower, are excluded from planning collisions.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。积木（包括手持积木及已搭建的塔）不参与检查。
    ```

## QA 问题与回答格式

按初始中心环境 X 递增编号，X 相同时按 Y 递增。六块积木各高多少厘米？

```json
{
  "answers": {
    "block_1_height_cm": 3.000,
    "block_2_height_cm": 4.000,
    "block_3_height_cm": 5.000,
    "block_4_height_cm": 6.000,
    "block_5_height_cm": 7.000,
    "block_6_height_cm": 8.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 搭建结果 `tower` | `single_tower`：所有参与搭建的积木通过向上支撑的接触力连接至同一个桌面底座。支撑力的竖直分量须超过 0.01 N，取最近一个控制步内各物理步的平均值。 |
| 搭建结果 `tower` | `inside_region`：所有参与搭建的积木，其完整包围盒的 XY 投影均位于绿色区域内。 |

参与搭建的积木包括水平包围盒与绿区内部相交的积木，以及沿积木间支撑关系连接到它们的积木。没有参与搭建的积木时，两项均为未达标。

## 操作误差与成功条件

将水平包围盒完全落在绿色正方形内的积木计入集合 `B`。`H` 为这些积木的最高点到桌面的竖直高度，`B` 为空时取 0。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 塔高误差 | `e = abs(H − 目标塔高)` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 区域内积木 | `B` 至少含一块积木 |
| 塔高 | `e ≤ 0.100 cm` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

本模式记录 `success` 和 `progress`，下表为完成进度的计算方式。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 完成进度 `p` | 当前区域内至少有一块积木且塔高误差 ≤ 0.100 cm 时为 1，否则为 0 | 0 或 1 |

## QA 误差与成功条件

`hᵢ` 为第 `i` 块积木的标称高度。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 单块高度有符号误差 | `δᵢ = 回答高度ᵢ − hᵢ` | cm |
| 单块高度绝对误差 | `eᵢ = abs(δᵢ)` | cm |
| 平均绝对误差 | `Σeᵢ / 6` | cm |
| 平均偏差 | `Σδᵢ / 6` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 逐块高度 | 六个回答高度均 > 0，且每块 `eᵢ ≤ 0.100 cm` |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单块高度得分 `sᵢ` | 按 `(eᵢ, sᵢ)` 节点 `(0, 100)`、`(0.100, 80)`、`(0.200, 50)`、`(0.400, 0)` 分段线性插值，`eᵢ` 以 cm 计；误差 ≥ 0.400 cm 或回答高度 ≤ 0 时得 0 分 | 0–100 |
| 总分 | `S = Σsᵢ / 6` | 0–100 |

`progress` 为六块积木中高度达标的比例。
