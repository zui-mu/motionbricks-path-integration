# MotionBricks 多人安全与路径约束说明

这部分代码属于外部适配层，不修改 NVIDIA MotionBricks 官方源码、模型结构或 checkpoint。

## 当前默认策略

现在默认流程是：

```text
paths.json
-> 平滑每个人的规划路径
-> 从平滑路径中提取转弯/曲率关键点
-> 每一帧读取 MotionBricks 实际生成的 root 位置
-> 把实际 root 投影回规划路径，得到当前进度
-> 用“方向、朝向、速度、短期目标/关键点”连续引导官方 MotionBricks 推理
-> 生成完整 G1 动作
-> 读取实际 root 轨迹做多人安全报告
-> Blender 合并显示
```

默认只做安全报告：

```text
--multi-agent-safety report
```

这样优先保留 MotionBricks 自己生成的自然走路动作。

## 为什么不再默认 auto-root-lock

`auto-root-lock` 会在发现多人距离风险后，把风险人物的 root 强行贴回规划路径。

它的优点是路径跟踪更严格，碰撞报告更容易通过。

它的缺点也很明显：root 是生成后被外力拖过去的，脚和身体动作没有同步重新生成，所以容易出现滑步、朝向不自然、身体被拽着走的感觉。

所以现在：

- 默认 `report`：自然度优先，只报告风险。
- 可选 `auto-root-lock`：安全兜底，但可能牺牲自然度。

## 新增的曲率关键点约束

这不是硬分段，也不是把路径切碎后拼接动作。

它做的是：

```text
平滑路径
-> 找出明显转弯点
-> 当人物接近转弯点时，把该点作为 MotionBricks 的短期 specific_target
-> 轻微减速，让模型自己完成转弯
-> 到达后继续向下一个目标走
```

这更接近“游戏循环”：

```text
看当前真实位置
-> 决定下一个局部目标
-> 生成下一小段自然动作
-> 再看真实位置
-> 再修正
```

## 关键参数

- `--path-constraints / --no-path-constraints`

  是否启用曲率关键点约束。默认启用。

- `--constraint-turn-degrees`

  多大的转弯角度会被认为是关键点。

- `--constraint-min-spacing-meters`

  两个关键点之间至少间隔多远，避免关键点太密导致动作抖动。

- `--constraint-lookahead-meters`

  关键点进入多远范围后才作为当前目标。

- `--constraint-slowdown-radius-meters`

  距离关键点多近开始轻微减速。

- `--constraint-speed-factor`

  关键点附近最低速度倍率。

## 当前边界

当前仍然不是完整的“多人实时在线重规划”。

现在实现的是：

```text
规划器先给每个人路线
-> MotionBricks 按路线连续生成动作
-> 生成后做多人安全报告
```

还没有实现：

```text
每一帧预测即将碰撞
-> 在线修改多人的路径/速度
-> 再把新控制实时喂给 MotionBricks
```

这会是下一层优化。
