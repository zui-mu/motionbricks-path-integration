# OpenUSD 多人恒速避障路径规划

这个项目用于在 `.usd`、`.usda`、`.usdc` 场景地面上规划多人行走路径。程序会把人物看成有半径的圆形实体，每个人可以有自己的半径、起点、终点和行走速度；人物开始移动后速度大小保持恒定，只通过改变运动方向来避让其他人和静态障碍。

当前实现借鉴了 RVO2/ORCA 的局部避障思路，但不是 `snape/RVO2` 官方 C++ 求解器。它更适合快速生成可执行、可视化的多人轨迹，不承诺全局总代价严格最优。严格恒速也意味着人物不会靠“停下来等别人”解决冲突；如果某个局面没有安全的恒速方向，程序会明确返回失败原因。

## 文件结构

- `scenario_editor.py`：可视化输入窗口。适合不知道模型坐标时使用，可以加载模型、设置人物参数、点击起点终点、保存配置并运行规划。
- `plan_multi.py`：核心多人规划程序。读取场景 JSON，输出 `paths.json` 和 `debug_map.png`。
- `visualize_multi.py`：结果可视化程序。读取 `paths.json`，输出轨迹总览图和 GIF 动画。
- `visualize_blender.py`：独立的 Blender 3D 可视化脚本。把 `paths.json` 中不同半径的人物自动生成为圆柱，并叠加到完整 USD 场景中。
- `planning_core.py`：通用底层功能，包括 USD 地面提取、三角面栅格化、A*、安全区域膨胀和连续碰撞检查。
- `scenario_multi_example.json`：场景配置示例。里面的模型路径和点位只是示例，实际使用时需要替换。
- `requirements.txt`：Python 依赖列表。

## 安装依赖

建议在项目目录中打开终端：

```powershell
cd E:\summer\0721\code\path_plan
python -m pip install -r requirements.txt
```

如果加载复杂 USD 曲面时报 `Complex USD faces require mapbox-earcut`，通常就是依赖没有装完整，重新执行上面的安装命令即可。

## 用窗口输入并运行

在项目目录中运行：

```powershell
python scenario_editor.py
```

窗口打开后按下面的流程操作：

1. 模型文件填：

```text
E:\summer\0717\model\walkable_floor.usdc
```

2. 点击“加载地图”。

3. 设置人数、每个人的半径、速度。

4. 在地图上给每个人点起点和终点。地图上的圆就是人物实际占地半径；调整半径只会改变当前人物能否通过某些窄区域和圆的大小，不会改变底图。

5. 场景配置路径填一个 JSON 文件路径（存储路径+\scenario.json格式），例如：

```text
E:\summer\0721\test\test_1\scenario.json
```

也可以理解成“文件夹路径\scenario.json”。

6. 输出目录填一个文件夹路径（存储路径+\scenario.json格式），例如：

```text
E:\summer\0721\test\test_1\output
```

7. 点击“保存配置”。

8. 点击“运行规划”。

运行完去输出目录看结果，例如：

```text
E:\summer\0721\test\test_1\output
```

里面主要看：

- `paths.json`：完整轨迹数据，给程序继续读取用。
- `overview.png`：所有人的起点、终点、参考路线和实际路线总览。
- `animation.gif`：多人圆形人物同步运动动画。

为了兼容旧版本脚本，可视化程序也会同时生成 `paths_overview.png` 和 `paths_animation.gif` 两个旧文件名。

## 命令行运行

如果已经有场景配置 JSON，也可以不用窗口，直接运行：

```powershell
python plan_multi.py --scenario E:\summer\0721\test\test_1\scenario.json --output E:\summer\0721\test\test_1\output
python visualize_multi.py --path E:\summer\0721\test\test_1\output\paths.json --output E:\summer\0721\test\test_1\output
```

第一条命令负责寻路，第二条命令负责生成图片和动画。`scenario_editor.py` 里点击“运行规划”时，本质上也是自动执行这两步。

## 在 Blender 中进行 3D 可视化

`visualize_blender.py` 不参与寻路，只读取已经成功生成的 `paths.json`，因此不会改变原来的规划结果。每次运行时，它会按照当次结果里的 `agents[].radius` 自动创建不同半径的圆柱，按照 `trajectory[].time_seconds` 在同一条 Blender 时间轴上同步运动，并绘制每个人的完整实际轨迹。

完整房间优先使用原始 `.blend` 文件，这样最容易保留家具、材质、灯光、相机和对象层级。USD 场景也仍然支持。运行 `.blend` 时，应当把房间文件放在 `--python` 之前，让 Blender 先打开房间，再运行可视化脚本：

```powershell
& "C:\Program Files\Blender Foundation\Blender 4.5\blender.exe" `
  "E:\模型文件夹\完整房间.blend" `
  --background `
  --python "E:\summer\0722\code\visualize_blender.py" `
  -- `
  --scene "E:\模型文件夹\完整房间.blend" `
  --paths "E:\summer\0722\test\test_1\output\paths.json" `
  --output "E:\summer\0722\test\test_1\output_3d" `
  --render-preview
```

注意，`--` 必须保留；它用来分隔 Blender 自己的参数和可视化脚本的参数。运行完成后，输出目录中主要有：

- `scene_animation.blend`：完整的可编辑 Blender 场景。用 Blender 打开后，可以直接播放、暂停或拖动底部时间轴。
- `animation_preview.png`：添加 `--render-preview` 时生成的预览图。
- `animation.mp4`：添加 `--render-video` 时生成的完整视频。长路径可能包含数千帧，渲染时间会明显长于生成 `.blend`。
- `visualization_report.json`：记录本次使用的场景、路径、人物半径和坐标变换参数。

第一次测试按下面顺序检查：

1. 复制或备份完整房间 `.blend`；脚本会另存结果，但源文件仍然不要放进输出目录并命名为 `scene_animation.blend`。
2. 打开要使用的 `paths.json`，确认 `success` 是 `true`、`termination_reason` 是 `all_agents_arrived`。
3. 先只使用 `--render-preview` 运行上面的命令，不要立刻渲染完整视频。
4. 打开输出的 `scene_animation.blend`，检查圆柱是否落在地板上、轨迹是否经过正确区域、不同人物半径是否不同。
5. 在 Blender 底部时间轴按空格播放，或拖动时间轴检查会车和避让时刻。
6. 如果圆柱落到家具表面，在 Blender 右侧大纲中找到真正地板的对象名称，然后添加 `--floor-object 地板名称`。
7. 如果轨迹整体位置不对，再调整 `--path-scale`、`--rotation-degrees` 和 `--offset`，不要移动源房间里的家具来迁就轨迹。

脚本会优先自动寻找名称中包含 `floor`、`ground`、`walkable` 或 `slab` 的网格作为地板，因此带有屋顶和天花板的房间不会再把最高表面误认为地面。当前房间会自动使用 `FLOOR_living_room_0_0_floor`。若场景中有多个候选地板，可以用 `--floor-object Floor` 指定地板物体名称中必须包含 `Floor`。平坦地面也可以跳过检测，直接指定高度：

```powershell
--ground-mode constant --floor-height 0
```

如果完整场景与寻路用的简单地板不能直接重合，可以用下面三个参数对轨迹整体配准，不需要修改代码：

- `--path-scale 1.0`：统一缩放轨迹坐标、人物半径和圆柱高度。
- `--rotation-degrees 0`：在地面平面内旋转轨迹。
- `--offset X Y Z`：在 Blender 坐标中整体平移轨迹。

例如：

```powershell
--path-scale 0.01 --rotation-degrees 90 --offset 2.5 -1.0 0
```

完整视频不是默认生成的，因为长时间多人轨迹可能需要渲染几千帧。建议先生成 `.blend` 和单张预览图，确认地板、人物半径、坐标和轨迹都正确后，再添加 `--render-video`。

默认概览相机会放在房间内部，避免屋顶遮住地面。如果仍然需要从外部观察，或者房间有特殊的顶棚结构，可以添加 `--hide-overhead` 隐藏名称中包含 `ceiling` 或 `roof` 的物体；这只影响可视化副本，不会修改源房间文件。

第一次动态渲染建议只生成前 10 秒，并把帧率暂时设为 15：

```powershell
--fps 15 --render-video --video-start-time 0 --video-end-time 10
```

这只会限制 MP4 的渲染区间；`scene_animation.blend` 里仍然保存所有人的完整时间轴。确认短视频正确后，最终渲染可以改成 `--fps 30 --render-video` 并删除两个时间范围参数。

## 输入配置

核心输入是一个 UTF-8 JSON 文件，主要字段如下：

- `usd_file`：场景模型路径，支持 `.usd`、`.usda`、`.usdc`。
- `agent_count`：人物数量，必须和 `agents` 数组长度一致。
- `agents`：人物列表。
- `agents[].id`：人物名称，必须唯一，例如 `person_1`。
- `agents[].radius`：人物圆形半径，必须大于 0。
- `agents[].start`：圆心起点坐标 `[x, y]`。
- `agents[].goal`：圆心终点坐标 `[x, y]`。
- `agents[].speed`：恒定行走速度，必须大于 0。旧配置里的 `max_speed` 仍可读取，但新配置建议使用 `speed`。

常用可选参数：

- `clearance`：人物圆边缘和墙、洞边缘之间额外保留的安全距离。
- `person_clearance`：两个人物圆边缘之间额外保留的安全距离。
- `resolution`：地图栅格边长。越小地图越精细，路径可能更贴合模型，但计算会更慢。
- `time_step`：仿真时间步。越小轨迹越细，动画更平滑，但输出点更多、计算更慢。
- `neighbor_distance`：多远以内的人会参与局部避让判断。
- `time_horizon`：向未来预测碰撞的时间长度。越大越早避让，也可能更保守。
- `angular_samples`：每一帧采样多少个运动方向。越大方向选择更细，通常路径更自然，但计算更慢。
- `max_simulation_time`：最大仿真时长，超过后判定规划未完成。
- `snap_distance`：起终点落在不可走区域时，允许自动吸附到附近安全点的最大距离。

所有长度和速度单位需要统一。如果 USD 模型按米建模，那么半径就是米，速度就是米/秒。

## 输出结果

`plan_multi.py` 会输出：

- `paths.json`：完整机器可读结果。
- `debug_map.png`：从模型提取出的原始可行走区域图，白色可走、深色不可走。

`visualize_multi.py` 会输出：

- `overview.png`：总览图。
- `animation.gif`：动画。
- `paths_overview.png`、`paths_animation.gif`：兼容旧版本的同内容副本。

`paths.json` 里比较重要的字段：

- `success`：是否所有人到达且最终复核安全。
- `termination_reason`：结束原因。正常是 `all_agents_arrived`；如果是 `no_constant_speed_motion_available`，说明严格恒速条件下当前局面找不到安全方向；如果是 `maximum_simulation_time_reached`，说明超过了最大仿真时长。
- `motion_model`：当前应为 `fixed-speed-direction-only`，表示只改方向、不改速度大小。
- `total_time_seconds`：仿真总时长。
- `planning_runtime_seconds`：程序实际运行耗时。
- `total_path_length`：所有人实际行走距离之和。
- `path_stretch_ratio`：实际路线长度相对静态最短参考路线的绕行比例，越接近 `1.0` 说明额外绕行越少。
- `validation.constant_speed_respected`：是否满足恒速约束，正常应为 `true`。
- `validation.collision_free`：最终复核是否无碰撞。
- `agents[].global_path`：每个人只考虑静态障碍时的参考路线。
- `agents[].trajectory`：每个人最终逐时间步轨迹，是最核心的输出。

`trajectory` 中每条记录大致长这样：

```json
{
  "time_seconds": 12.4,
  "position": [35.2, -61.7],
  "velocity": [0.73, 0.31],
  "speed": 1.0,
  "motion_duration_seconds": 0.1,
  "preferred_velocity": [1.0, 0.0],
  "action": "avoid"
}
```

通俗地说，`position` 是这一刻圆心在哪里，`velocity` 是这一刻朝哪个方向走，`speed` 是速度大小，`preferred_velocity` 是“不考虑别人时本来想怎么走”，`action` 表示这一帧是在正常走、避让，还是已经到达。

## 寻路过程

程序不是直接在 3D 模型上让小球乱试，而是分成“静态寻路”和“动态避障”两层：

1. 读取场景配置，确认模型路径、人数、半径、起终点、速度等输入合法。
2. 从 USD 模型里提取水平可行走地面，把地面投影成俯视 2D 地图。
3. 把 2D 地图栅格化。洞、缺失区域、地图外部都视为不可走区域。
4. 对每个人按自己的 `radius + clearance` 生成安全圆心地图。大半径人物会自动离墙和洞更远，小半径人物可能能通过更窄的地方。
5. 每个人先单独跑 A*，得到一条只绕开静态障碍的参考最短路线。
6. 对 A* 路线做直线简化，去掉栅格造成的锯齿，让参考路线更接近自然走法。
7. 进入多人仿真。每个时间步里，每个人先沿着自己的参考路线得到一个“理想方向”。
8. 程序在固定速度圆周上采样多个候选方向。候选方向速度大小都等于这个人的 `speed`，不会包含减速或等待。
9. 对每个候选方向预测未来一段时间内是否会靠其他人太近，并结合“是否接近理想方向、是否突然大转弯、是否提前避让、通行优先级”等因素打分。
10. 给所有人选出当前时间步的运动方向，并做连续圆形扫掠碰撞检查，避免两个采样点之间穿模相撞。
11. 如果有冲突，程序会优先让通行权较低的人重新选择方向；如果所有恒速方向都不安全，就返回失败，不会偷偷停下或降速。
12. 重复仿真直到所有人到达终点，或达到最大仿真时长，或严格恒速条件下无安全方向。
13. 最后再独立复核整条轨迹，检查是否撞静态障碍、是否撞人、是否违反恒速约束，然后写入 `paths.json`。

简单理解：A* 负责“先知道大概要往哪里走”，RVO 风格的局部避障负责“多人靠近时每一帧往哪个方向闪开”，连续碰撞检查负责“确认圆形人物真的没有碰到”。

## 参考

- [snape/RVO2](https://github.com/snape/RVO2)
- [Reciprocal n-body Collision Avoidance](https://gamma-web.iacs.umd.edu/RVO2/)
- [Optimal Reciprocal Collision Avoidance](https://gamma-web.iacs.umd.edu/ORCA/)
- [Optimal Multi-agent Path Finding in Continuous Time](https://arxiv.org/abs/2508.16410)
