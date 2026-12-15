# 奶茶杯高度选择

## 最大步数

1800

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标杯总高度（杯底至吸管顶） | 每轮从五个候选杯的总高度中选取 | cm |
| 候选杯总高度 | 12.96、14.31、15.75、16.92、18.36 | cm |
| 候选杯数量 | 5 | 个 |
| 操作与 QA 高度容差 | 0.100 | cm |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Choose the cup whose total height from its bottom to the highest point of its straw is {target_size_cm} cm. Place it on the red platform with its whole top-view outline inside the platform boundary and release it. No other cup may overlap the platform, and every cup must stay upright. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择从杯底到吸管最高点的总高度为 {target_size_cm} cm 的杯子。将其放到红平台上，使其俯视轮廓完整位于平台边界内，然后松开。其他杯子不得与平台重叠，所有杯子保持直立。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Choose the cup whose total height from its bottom to the highest point of its straw is {target_size_cm} cm. Place it on the red platform with its whole top-view outline inside the platform boundary and release it. No other cup may overlap the platform, and every cup must stay upright. Upright rulers stand beside the cups. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        选择从杯底到吸管最高点的总高度为 {target_size_cm} cm 的杯子。将其放到红平台上，使其俯视轮廓完整位于平台边界内，然后松开。其他杯子不得与平台重叠，所有杯子保持直立。杯子旁设有竖直标尺。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Report the total height of each of the {cup_count} cups, from its bottom to the highest point of its straw. Number the cups 1 to {cup_count} by increasing initial centre X, breaking ties by increasing Y; keep this numbering if cups move. Each absolute error must not exceed {qa_tolerance_cm} cm. Submit all heights using answer.
        ```

    === "中文翻译"

        ```text
        报告全部 {cup_count} 个杯子从杯底到吸管最高点的总高度。按初始中心 X 递增将杯子编号为 1 至 {cup_count}，X 相同时按 Y 递增；杯子移动后编号不变。每个绝对误差不得超过 {qa_tolerance_cm} cm。使用 answer 提交全部高度。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed red platform is included in planning collisions. Cups, including held cups, are excluded.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定红平台参与规划碰撞检查。杯子（包括已抓持的杯子）不参与检查。
    ```

## QA 问题与回答格式

五个杯子从杯底到吸管最高点的总高度分别是多少（cm）？按初始中心环境 X 递增编号，X 相同时按 Y 递增；编号在杯子移动后不变。

```json
{
  "answers": {
    "cup_1_height_cm": 0.000,
    "cup_2_height_cm": 0.000,
    "cup_3_height_cm": 0.000,
    "cup_4_height_cm": 0.000,
    "cup_5_height_cm": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 目标杯 | `inside_region`：完整碰撞轮廓的 XY 投影位于红平台边界内。 |
| 目标杯 | `upright`：倾斜不超过 5°。 |

## 操作误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 所选杯与目标杯的高度差 | e = abs(所选杯总高度 − 目标杯总高度) | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 目标杯放置 | 正确目标杯的底面中心投影落在红平台边界内 |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

高度取资产尺寸缩放后的杯底至吸管顶总高度，不随杯子倾斜改变。

### 操作评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 任务内置分 | 恰有一杯入区时，按 `(e, S)` 节点 `(0, 100)`、`(0.100, 80)`、`(0.200, 50)`、`(0.400, 0)` 分段线性插值，`e` 以 cm 计；`e ≥ 0.400 cm` 或选择不唯一时得 0 分 | 0–100 |
| 批量统计分（`score_completed_experiments.py`） | 正确目标杯通过稳定放置验证，且同时满足 `upright` 和 `inside_region` 时本轮成功、得 100 分，否则得 0 分；任务分为 10 轮成功率 × 100 | 0 或 100 |

稳定验证决定成功状态，分数按最终高度差计算。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 每杯高度误差 | eᵢ = abs(第 i 杯回答高度 − 第 i 杯真实总高度)，i = 1…5 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 全部杯子高度 | 每杯 `eᵢ ≤ 0.100 cm`（数值余量 0.0001 cm），且五个答案均完整有效 |

### QA 评分

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 单杯得分 | 按 `(eᵢ, sᵢ)` 节点 `(0, 100)`、`(0.100, 80)`、`(0.200, 50)`、`(0.400, 0)` 分段线性插值；`eᵢ` 以 cm 计，`eᵢ ≥ 0.400 cm` 得 0 分 | 0–100 |
| 总分 | `S = Σsᵢ / 5`，每杯占 20% | 0–100 |
