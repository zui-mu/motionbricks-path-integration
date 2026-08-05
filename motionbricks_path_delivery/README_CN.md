# MotionBricks 路径驱动完整推理（Windows 原生）

这个目录是外部适配层。它不修改 NVIDIA 官方 MotionBricks 源码、模型结构或 checkpoint。

实际链路是：

```text
paths.json
  -> 本目录的路径适配器
  -> 官方 full_navigation_agent
  -> 官方 root model -> pose model -> VQVAE decoder
  -> 模型生成的 G1 动作 NPZ
  -> Blender Armature 动画
```

## 文件说明

- `motionbricks_path_adapter.py`：读取多智能体 `paths.json`，选择一个智能体并重采样。
- `planner_control_bridge.py`：闭环路径控制器；每一帧读取 G1 实际 root，投影回规划路径，再生成下一段 MotionBricks 控制。
- `run_motionbricks_path_inference.py`：加载官方完整模型链，用路径替代 WASD 键盘控制。
- `inspect_motionbricks_output.py`：检查输出是否完整、有限且旋转矩阵有效。
- `blender_import_motionbricks.py`：在 Blender 中创建 34 关节 G1 骨架并烘焙模型动画。

默认控制方式现在是闭环：`实际 G1 root -> 最近路径进度 -> 局部前视目标 -> 官方 MotionBricks 推理`。旧版按时间戳取目标点的开环控制仍可用，运行时加 `--open-loop-time-control` 即可做对比。

## 当前电脑上的固定环境

Windows Python：

```text
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe
```

官方仓库：

```text
C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl
```

## E 盘交付位置和模型位置

适配代码与生成结果可以放在：

```text
E:\summer\0731\motionbricks_decoder_delivery\motionbricks_path_full_inference
```

2.3 GB 左右的官方模型和源码仍在 C 盘已验证位置。运行器默认从该位置加载，不需要重复复制，也不会修改它：

```text
C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl
```

如果以后移动官方仓库，可用 `--repo 新路径` 指定，或者设置 `MOTIONBRICKS_REPO` 环境变量。

## 先做短测试

最简单的方法是在 Windows PowerShell 中输入：

```powershell
cd E:\summer\0731\motionbricks_decoder_delivery\motionbricks_path_full_inference
.\run_verified_short_test.ps1
```

这个脚本会自动查找当前电脑已有的 `multi_output_test\paths.json`。也可以明确指定其他输入：

```powershell
.\run_verified_short_test.ps1 -PathsJson "你的 paths.json 完整路径" -Agent A
```

如果 PowerShell 提示禁止运行脚本，不要修改全局策略，改用下面的完整 Python 命令。

完整 Python 命令：

在 Windows PowerShell 输入（整段是一条命令）：

```powershell
cd E:\summer\0731\motionbricks_decoder_delivery\motionbricks_path_full_inference

C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe .\run_motionbricks_path_inference.py `
  --paths "C:\Users\zuimu\Documents\多人寻路\path_plan_work\multi_output_test\paths.json" `
  --agent A `
  --max-seconds 3 `
  --output .\output\agent_A_3s.npz
```

第一次加载 2.3 GB 左右的官方模型会花一段时间。终端打印 `official models loaded` 后才进入逐帧推理。

检查输出：

```powershell
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe .\inspect_motionbricks_output.py .\output\agent_A_3s.npz
```

成功标志：

```text
motionbricks_path_inference_ok: True
motionbricks_output_valid: True
```

## 在 Blender 中打开

如果 `blender.exe` 已加入 PATH：

```powershell
blender --background --python .\blender_import_motionbricks.py -- `
  .\output\agent_A_3s.npz `
  .\output\agent_A_3s.blend
```

如果 NPZ 元数据里已经带了 `source_usd_file`，脚本会自动导入对应的地板 `.usdc`。也可以手工指定：

```powershell
blender --background --python .\blender_import_motionbricks.py -- `
  .\output\agent_A_3s.npz `
  .\output\agent_A_3s.blend `
  --ground-usdc "E:\summer\0801\walkable_floor.usdc"
```

如果要把动作放进现有的房间场景，比如 `E:\summer\0722\moddle\room_true.blend`，再加上：

```powershell
blender --background --python .\blender_import_motionbricks.py -- `
  .\output\agent_A_3s.npz `
  .\output\agent_A_3s.blend `
  --base-blend "E:\summer\0722\moddle\room_true.blend"
```

也可以打开 Blender，切到 `Scripting`，打开本目录的 `blender_import_motionbricks.py`。命令行方式更稳定，因为它能明确传入 NPZ 路径。

Blender 场景中：

- `MotionBricks_G1`：模型输出驱动的 34 关节骨架。
- 蓝线 `Planned_Path`：输入规划路径。
- 红线 `MotionBricks_Root_Path`：模型实际生成的根节点路径。
- 如果提供了地板 `.usdc`，脚本会优先导入真实场景；没有的话才回退到自动生成平面。

## 跑完整路径

去掉 `--max-seconds 3` 即可。示例中智能体 A 在 134.6 秒到达，程序默认再生成 3 秒官方 idle 过渡，30 FPS 下约 4130 帧。务必先看短测试的蓝线/红线偏差和动作质量，再跑完整版本。

## 坐标和单位

现有路径文件声明为 `Z` 轴向上、`X/Y` 为地面坐标，正好与 MuJoCo/Blender 的地面约定一致。程序会把智能体起点平移到 `(0, 0)`，但保留原始起点到输出元数据中。

如果路径规划的一格不是一米，使用 `--path-scale` 转换。例如一格等于 0.5 米：

```text
--path-scale 0.5
```

默认使用 2 秒路径前视。对当前完整样例，它让模型稳定段平均速度保持约 1.207 m/s（规划为 1.2 m/s），同时把根路径平均误差降到约 0.160 米。可用 `--lookahead-seconds` 调整，但不要为了完全贴线而盲目增大。

新版闭环输出会同时保存两类误差：

- `root_path_error_*`：同一时间戳下，模型 root 与规划点的距离。闭环控制不再强制人物必须在同一秒到达同一个规划采样点，所以这个值可能偏大。
- `cross_track_error_*`：模型 root 到当前最近路径位置的横向误差。这个值更能反映人物是否贴着路线走。

## 当前多人流程

`run_motionbricks_multi_agent.py` 现在执行：

```text
每人单独的静态主路线
  -> 每人一条连续 MotionBricks 名义生成
  -> 读取所有人的实际 root，预测未来时间占用冲突
  -> 比较“谁让行”更安全，生成连续减速时间表
  -> 同步缩放路径时钟、target_vel 和 specific_target_positions
  -> 受影响人物从第 0 帧连续重跑
  -> 静态 + 动态实际 root 联合验证
```

示例：

```powershell
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe .\run_motionbricks_multi_agent.py `
  --paths "你的 paths.json 完整路径" `
  --output-dir ".\output\multi" `
  --repo "C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl"
```

默认最终验证不安全时命令会报错并保留诊断文件，避免把不安全动画继续当作可交付结果。仅做调试时可加
`--no-fail-on-unsafe`。重点查看 `multi_agent_safety_report.json`：

- `dynamic_collision_free`：人物之间的 root 圆盘是否安全；
- `static_collision_free`：人物相对 USDC 可行走区域是否安全；
- `planned_clearance_margin`：规划路线本身有多少静态余量；
- `generated_tracking_clearance_loss`：自然动作跟踪消耗了多少余量。

当前多人协调是离线预测迭代，不是 MotionBricks 模型内部的群体避碰，也不是多个模型状态同进程逐帧
lockstep。每次重跑仍从第 0 帧到结束只使用一个连续官方上下文，不拼接动作、不锁 root、不修改生成骨架。

Blender 当前显示真实 34 关节骨架动画，尚未给骨架蒙皮人物外观。给 G1 网格蒙皮或将动作重定向到其他人物，是下一层可视化工作，不会改变这里生成动作的模型来源。
