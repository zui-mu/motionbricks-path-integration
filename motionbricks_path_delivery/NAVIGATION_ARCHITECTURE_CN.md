# MotionBricks 路径导航架构

本目录是外部适配层，不修改 NVIDIA MotionBricks 官方源码、checkpoint 或模型结构。

## 当前主流程

```text
USDC 可行走地板
  -> 单人静态 A* 主路线
  -> 静态地图和安全距离场
  -> MotionBricks 连续生成名义动作
  -> 读取实际 root 轨迹并预测多人冲突
  -> 选择让行者，生成累计的连续速度时间表并重新连续生成受影响人物
  -> 静态 + 动态联合验证
  -> Blender 导出
```

这里的“连续生成”是指每个人从第 0 帧到最后一帧使用同一个官方
`full_navigation_agent` 上下文，不 reset、不切片拼接、不修改已生成骨架。
MotionBricks 官方本身以短 token 递归生成，因此控制输入可以在生成过程中更新。

## 模块边界

- `motionbricks_path_adapter.py`：读取和连续采样主路线。
- `planner_control_bridge.py`：根据实际 MB root 做单人闭环路径跟踪。
- `navigation_safety.py`：使用实际 root 速度、模型响应滞后和静态距离场过滤输入，不修改动作输出。
- `navigation_schedule.py`：连续减速时间表，同时缩放速度和路径时钟。
- `multi_agent_coordinator.py`：从实际 MB root 预测多人占用冲突，比较双方让行结果并累计时间表。
- `run_motionbricks_path_inference.py`：一个人物的一次完整连续官方推理。
- `run_motionbricks_multi_agent.py`：名义生成、预测协调、连续重跑和联合验证。
- `multi_agent_safety.py`：同时检查人物间根节点距离和静态地图净空。

## 新默认行为

- 初始方向在第 0 帧对齐第一段路径，不播放人为原地转身。
- 不使用手工 start delay；协调模式会忽略旧的延迟表。
- 不使用 root lock。
- 不使用 foot planting。
- 不做终点 root brake、下半身冻结或上半身程序化平滑。
- 路径规划按 `single_agent_static` 生成静态主路线，多人时序交给下游控制器。
- 路径规划输出 `static_map`，MB 控制层不再把固定线距误称为静态安全。
- 减速会同步作用于路径时钟、`target_vel` 和 `specific_target_positions`，不会发送互相矛盾的控制。
- 多轮协调会继承上一轮速度时间表，不会解决新冲突时重新引入旧冲突。
- 最终实际 root 验证不通过时默认返回失败，但保留 NPZ 和 JSON 诊断文件。

## 安全语义

`paths.json` 是主方向，不是必须逐帧执行的 root 动画。静态安全由同一 USDC
栅格和 G1 有效半径约束；动态安全使用实际生成 root 的未来占用预测。
发生风险时优先连续减速，保持移动方向和朝向一致，不用突然原地等待。

静态地图控制会考虑当前实际 root 速度和 MotionBricks 的响应滞后，提前选择仍位于
安全走廊内的短期方向。它不是碰撞物理引擎：如果规划路线本身只剩毫米级余量，
模型的自然 root 摆动可能无法同时满足“动作自然”和“圆盘严格不越界”。最终报告会分别给出：

- `planned_clearance_margin`：规划路线本身的静态余量；
- `generated_tracking_clearance_loss`：MotionBricks 实际跟踪消耗的余量；
- `failure_class`：规划走廊不足，还是生成 root 离开了安全走廊。

离线 Blender 动画采用预测迭代：最终保留的每个 NPZ 仍是一条完整、连续的
MotionBricks 输出。若最终报告的 `collision_free` 为 false，结果只能用于诊断，
不能视为安全交付。

当前多人协调是离线预测迭代：名义连续生成、读取实际 root、计算时间表、再连续重跑受影响人物。
最终每个人仍是一条没有拼接的官方生成序列，但还不是把多个模型状态同时常驻在一个进程中的
逐帧 lockstep 在线仿真。

## 实验性同步 tick 模式

`run_motionbricks_multi_agent.py --runtime-mode realtime_tick` 会启用实验性的
游戏式同步控制循环：

1. 以 30 FPS 同步读取所有人物当前已生成的官方 `qpos` root；
2. 每个人根据实际 root 做自己的闭环路径控制和静态安全过滤；
3. 外部监督器统一预测人物间未来占用；
4. 为预测冲突区建立稳定路权，让更接近冲突区的人先通过；只平滑缩放让行者的速度和
   短期目标距离，不修改朝向、不拖动 root；
5. 把修正后的控制输入交给各自连续的官方 MotionBricks 上下文；
6. 官方 agent 逐帧消费动作缓冲，并按其原生 `controller_dt` 周期生成新的动作块。

为了避免每个人复制一整套模型权重，该模式共享一套 root、pose、VQVAE 模型，只保存
每个人独立的官方帧缓冲、游标和路径控制器状态。输出 NPZ 格式与现有 Blender 导入器兼容。

这里的“实时”首先指控制数据流按游戏 tick 在线更新。实际墙钟速度仍取决于 GPU、人物数量和
官方 PyTorch 推理耗时；当前实现按人物顺序生成新动作块，尚未实现多人 batch 推理。
