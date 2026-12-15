# 木板定长悬挑

## 最大步数

1200

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 推动方向 | ＋X、−X、＋Y、−Y | 环境轴 |
| 目标悬挑长度 | 3–10，整数 | cm |
| 初始有符号悬挑 | −24 至 −4 | cm |
| 悬挑容差 | 0.100 | cm |
| 方向角容差（仅判定） | 3.000 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Push the orange board along environment {direction} until its front extends {target_cm} cm beyond the gray platform edge. Overhang error must not exceed {tolerance_cm} cm. Slide without lifting, keeping it aligned within {angle_tolerance_deg} degrees of the pushing direction, and supported by the platform. Keep the board flat and its centre above the platform. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        沿环境 {direction} 方向推动橙色木板，直到前端超出灰色平台边缘 {target_cm} cm。伸出距离误差不得超过 {tolerance_cm} cm。滑动时不要抬起木板，使其与推动方向的夹角不超过 {angle_tolerance_deg} 度，并由平台支撑。木板须保持平放，中心保持在平台上方。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Push the orange board along environment {direction} until its front extends {target_cm} cm beyond the gray platform edge. A numbered ruler runs along the pushing direction. Overhang error must not exceed {tolerance_cm} cm. Slide without lifting, keeping it aligned within {angle_tolerance_deg} degrees of the pushing direction, and supported by the platform. Keep the board flat and its centre above the platform. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        沿环境 {direction} 方向推动橙色木板，直到前端超出灰色平台边缘 {target_cm} cm。沿推动方向设有带数字的标尺。伸出距离误差不得超过 {tolerance_cm} cm。滑动时不要抬起木板，使其与推动方向的夹角不超过 {angle_tolerance_deg} 度，并由平台支撑。木板须保持平放，中心保持在平台上方。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the board's initial signed overhang along environment {direction}: beyond the platform edge is positive, inside is negative. Submit initial_overhang_cm using answer; absolute error must not exceed {qa_tolerance_cm} cm.
        ```

    === "中文翻译"

        ```text
        估计木板沿环境 {direction} 方向的初始有符号悬挑距离：超出平台边缘为正，位于边缘以内为负。使用 answer 提交 initial_overhang_cm；绝对误差不得超过 {qa_tolerance_cm} cm。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed gray platform collision mesh is included in collision checking. The orange board is excluded, including while held.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定灰色平台的碰撞网格参与检查；橙色木板不参与，包括夹持期间。
    ```

## QA 问题与回答格式

估计木板初始时沿推动方向的最前端，相对该方向对应的平台前缘的有符号轴向距离，单位为 cm。沿推动方向越过平台前缘为正，仍在前缘内侧为负。

初始木板前端沿指定推动方向相对平台前缘的有符号距离是多少（cm）？伸出为正，缩进为负。

```json
{
  "answers": {
    "initial_overhang_cm": -12.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 木板 | `above_platform`：木板中心的 XY 投影在平台内，中心高度不低于平台顶面；`upright`：木板局部 +Z 轴与环境 +Z 轴夹角不超过 5°，绕竖直轴旋转不限。允许任务要求的前端悬挑。 |

## 操作误差与成功条件

以平台前缘中心为原点，木板包围盒顶点沿推动方向和横向的投影为 `(aᵢ, bᵢ)`，平台宽度为 `W`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 悬挑长度绝对误差 `absolute_error_cm` | 实际悬挑 `h = max(aᵢ)`，`e = abs(h − 目标悬挑)` | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 悬挑长度 | `e ≤ 0.100 cm` |
| 木板朝向（仅判定） | 木板局部 +X 轴在 XY 平面的投影与推动方向的方位角差 ≤ 3.000° |
| 横向边界 | 每个顶点均满足 `abs(bᵢ) ≤ W/2` |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

`score` 只按悬挑长度绝对误差计算。朝向和侧边界仅参与成功判定，因此长度满分时仍可能判失败。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((1 − e) / 0.9, 0, 1)`，`e` 以 cm 计；≤0.100 cm 得满分，≥1 cm 得0分 | 0–100 |

辅助进度 `progress` 在当前悬挑、朝向及侧边界条件全部满足时为1，否则为0。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 初始悬挑估计误差 | `e = abs(回答 − 初始悬挑)`。初始悬挑取木板最前端相对平台前缘的轴向投影，伸出为正，缩进为负 | cm |

| 判定项 | 成功条件 |
| --- | --- |
| 初始有符号悬挑 | `e ≤ 0.100 cm` |

### QA 评分

`score` 按初始有符号悬挑的估计绝对误差计算。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((1 − e) / 0.9, 0, 1)`，`e` 以 cm 计；≤0.100 cm 得满分，≥1 cm 得0分 | 0–100 |

辅助进度 `progress` 在回答满足成功条件时为1，否则为0。
