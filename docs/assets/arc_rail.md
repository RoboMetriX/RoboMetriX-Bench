---
description: 获取圆弧滑轨资产，了解关节规格并查看抓取候选。
---

# 圆弧滑轨

银色圆弧轨道固定在桌面，橙红色滑块绕圆心沿轨道移动，蓝色端挡位于关节坐标较小的一端。滑块的上壳、材质和上壳碰撞体复用直线滑轨；轨道和底部槽口由同一组截面绕圆心扫掠生成。

| 项目 | 默认资产 |
| --- | --- |
| 目录 | `Assets/Object/Articulation/arc_rail/r200mm_120deg/` |
| 滑块中心轨迹半径 | 20 cm |
| 可动角度 | 0–120° |
| 中心刻线总行程 | 41.89 cm |
| 初始角度 | 60° |
| 槽口配合间隙 | 0.3 mm |
| 关节 | 固定基座、被动 Z 轴转动关节 |

实体轨道在关节行程两端额外预留滑块和端挡空间。距离按中心刻线的净弧长计算：`半径 ×（初始关节角 − 当前关节角）`，角度使用弧度。

## 获取资产

滑轨随[基准资产](../getting-started.md#assets)提供。Data coming soon。默认规格的对象集合配置为 `configs/tasks/object_sets/arc_rail.yml`。任务提示词和评分见[圆弧滑轨滑动](../tasks/arc_slide_block/index.md)。

## 抓取候选

三组候选沿用滑块上壳坐标系：Piper 966 个、ARX X5 660 个、Franka Panda 449 个。

查看 Franka Panda 候选：

```bash
uv run python scripts/open_grasp_editor.py \
  "$ROBOMETRICX_ASSETS_DIR/Object/Articulation/arc_rail/r200mm_120deg/Aligned.usd"
```
