# 来源与边界

## NVIDIA 官方内容（未修改）

本交付目录运行时调用本机官方仓库中的：

- `motionbricks.motion_backbone.inference.motion_inference`
- `motionbricks.motion_backbone.demo.full_agent.full_navigation_agent`
- 官方 root、pose、VQVAE checkpoint
- 官方 `G1-clip.ckpt` 和 G1 骨架 XML

官方仓库位于：

```text
C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl
```

本次工作没有编辑该仓库中的 Python 源码、配置、checkpoint 或资源。

## 本项目新增的适配内容

- 解析路径规划项目的 `paths.json`。
- 用路径的方向、速度和前视目标替代官方 WASD 键盘控制。
- 调用官方完整 `root -> pose -> VQVAE decoder` 推理。
- 保存模型生成的 G1 qpos、34 关节位置与旋转。
- 在 Blender 中创建骨架、烘焙动作并显示规划/实际路径。

适配器没有手写步行动画，也没有用静态人物沿曲线平移冒充模型动作。

## 经过验证的样例

输入：

```text
C:\Users\zuimu\Documents\多人寻路\path_plan_work\multi_output_test\paths.json
```

选择智能体：`A`

完整输出：`output\agent_A_full.npz`

- 30 FPS
- 4129 帧，137.6 秒
- 505 次官方完整模型分段生成
- 34 个关节，29 个可动关节均有运动
- 最后 0.5 秒根速度为 0
- 最终根节点距离规划终点约 0.106 米
- 平均根路径误差约 0.160 米，最大约 0.599 米
- 稳定行走段模型根平均速度约 1.207 m/s，规划速度为 1.2 m/s

当前验证结果使用 2 秒路径前视。程序没有强制覆盖根节点位置；路径跟踪仍通过官方弹簧控制和完整模型生成，以保留自然运动连续性。

## 尚未完成

- 当前 Blender 导入器创建并播放真实 34 关节骨架，但尚未给骨架蒙皮 G1 外观网格。
- 本机未检测到 Blender 安装，因此导入脚本已通过 Python 语法检查，但尚未在这台电脑上实际保存 `.blend`。
- 当前运行命令一次选择一个智能体；多智能体需要逐个生成，再在 Blender 中合并场景。
