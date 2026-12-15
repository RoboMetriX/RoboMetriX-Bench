# 双杆夹角摆放

## 最大步数

1200

## 目标参数

| 参数 | 范围或固定值 | 单位 |
| --- | --- | --- |
| 目标顺时针夹角 | 30–270，整数 | ° |
| 参考杆初始朝向 | 0–359，整数 | ° |
| 放置区域半径 | 18 | cm |
| 角度容差 | 0.500 | ° |

## 规划模式

`joint`

## 三种模式的提示词

=== "original"

    === "英文原文"

        ```text
        Place the short yellow rod fully inside the circle, with its blue-tail-to-red-head direction {target_angle_deg} degrees clockwise from the fixed gray rod, viewed from above. Angular error must not exceed {angle_tolerance_deg} degrees. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将黄色短杆整体放入圆内。从上方观察，其蓝尾到红头的有向朝向应相对固定灰杆顺时针旋转 {target_angle_deg} 度。角度误差不得超过 {angle_tolerance_deg} 度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "visual_assisted"

    === "英文原文"

        ```text
        Place the short yellow rod fully inside the circle, with its blue-tail-to-red-head direction {target_angle_deg} degrees clockwise from the fixed gray rod, viewed from above. A numbered protractor surrounds the circle. Angular error must not exceed {angle_tolerance_deg} degrees. After completing the task, return both arms to their initial poses, then call done.
        ```

    === "中文翻译"

        ```text
        将黄色短杆整体放入圆内。从上方观察，其蓝尾到红头的有向朝向应相对固定灰杆顺时针旋转 {target_angle_deg} 度。圆外环绕带数字的量角器。角度误差不得超过 {angle_tolerance_deg} 度。完成任务后，将双臂返回初始位姿，再调用 done。
        ```

=== "qa"

    === "英文原文"

        ```text
        Estimate the fixed gray rod's blue-tail-to-red-head heading counterclockwise from environment +X, viewed from above, in [0, 360). Submit reference_heading_env_deg using answer; angular error must not exceed {qa_angle_tolerance_deg} degrees.
        ```

    === "中文翻译"

        ```text
        从上方观察，估计固定灰杆蓝尾到红头的有向朝向角，以环境 +X 为零度参考，逆时针计角，范围 [0, 360)。使用 answer 提交 reference_heading_env_deg；角度误差不得超过 {qa_angle_tolerance_deg} 度。
        ```

## cuRobo 碰撞说明

=== "英文原文"

    ```text
    CuRobo checks reachability, robot self-collisions, the other arm, the table, and the camera stand. Task collision scope: The fixed gray reference rod is included in collision checking. The movable short yellow rod is excluded, including while held.
    ```

=== "中文翻译"

    ```text
    cuRobo 检查可达性、机器人自碰撞、双臂间碰撞、桌面和相机支架。固定灰色参考杆参与碰撞检查；可移动黄色短杆不参与，包括夹持期间。
    ```

## QA 问题与回答格式

固定灰杆从蓝尾指向红头的初始桌面朝向是多少度？从环境 +X 逆时针计量，取值范围为 `[0, 360)`。

```json
{
  "answers": {
    "reference_heading_env_deg": 0.000
  }
}
```

## 硬性指标

| 检查对象 | 判定规则 |
| --- | --- |
| 可移动杆 | `inside_region`：杆的完整包围盒 XY 投影位于圆内。固定参考杆不参与此项。 |

## 操作误差与成功条件

将每根杆从蓝尾指向红头的方向投影到 XY 平面，朝向角为 `θ = atan2(Δy, Δx)`（度）。实际顺时针夹角为 `α = (θ参考 − θ短杆) mod 360°`。

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 夹角绝对误差 `angle_error_deg` | `d = abs(α − 目标角)`，`e = min(d, 360° − d)` | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 顺时针夹角 | `e ≤ 0.500°` |
| 短杆在圆内 | 每个角点的 XY 投影均位于半径 18 cm 的圆内（几何数值余量 0.0001 cm） |
| 持续步数 | 连续 10 个验证步均满足上述条件 |

### 操作评分

`score` 只按夹角绝对误差计算。短杆在圆内仅参与成功判定，因此角度满分时仍可能判失败。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((5 − e) / 4.5, 0, 1)`，`e` 以度计；≤0.5° 得满分，≥5° 得0分 | 0–100 |

辅助进度 `progress = (夹角条件满足数 + 圆内条件满足数) / 2`，每项满足记1，否则记0。

## QA 误差与成功条件

| 计算项 | 计算方法 | 单位 |
| --- | --- | --- |
| 圆周角误差 | 令 `d = abs((round(回答角, 3) mod 360°) − 初始参考杆朝向角)`，取 `e = min(d, 360° − d)` | ° |

| 判定项 | 成功条件 |
| --- | --- |
| 回答角范围 | 舍入前满足 `0° ≤ 回答角 < 360°` |
| 参考杆朝向 | `e ≤ 0.500°` |

### QA 评分

`score` 按参考杆朝向的圆周角绝对误差计算。

| 评分项 | 计算方式 | 分值范围 |
| --- | --- | --- |
| 总分 `score` | `S = 100 × clamp((5 − e) / 4.5, 0, 1)`，`e` 以度计；≤0.5° 得满分，≥5° 得0分 | 0–100 |

辅助进度 `progress` 在回答满足成功条件时为1，否则为0。
