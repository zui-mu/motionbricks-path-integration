# Windows 原生 MotionBricks 环境状态

更新时间：2026-08-01

## 当前结论

这台电脑已经可以在 Windows 原生环境中运行 MotionBricks 的完整模型最小推理链路。

已验证内容：

- Windows 原生 Python 环境已创建。
- PyTorch GPU 版可用。
- CUDA 可识别 RTX 4070 Laptop GPU。
- 官方 MotionBricks 源码和 checkpoint 已复制到 Windows 目录。
- 官方 root model 和 pose model checkpoint 已成功加载。
- 最小完整推理测试通过，输出 `minimal_inference_ok: True`。

这说明：后续可以继续做 Windows 原生的 `paths.json -> MotionBricks 动作补齐 -> Blender 可视化`，不必把最终运行流程绑定在 WSL 上。

## 关键路径

Windows 原生 conda：

```text
C:\Users\zuimu\Documents\motionbricks\win_miniforge
```

Windows 原生环境：

```text
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win
```

Windows 侧官方仓库：

```text
C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl
```

MotionBricks 子项目：

```text
C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl\motionbricks
```

## 重要 checkpoint

```text
G1-clip.ckpt: 7,761,041 bytes
pose model: 1,639,126,476 bytes
root model: 409,551,754 bytes
VQVAE model: 285,607,244 bytes
```

这些不是 LFS 指针文件，而是真实权重。

## 已验证命令

验证 Python：

```powershell
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe --version
```

结果：

```text
Python 3.10.20
```

验证 PyTorch GPU：

```powershell
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')"
```

结果：

```text
2.5.1+cu121
True
NVIDIA GeForce RTX 4070 Laptop GPU
```

验证 MotionBricks 最小完整推理：

```powershell
C:\Users\zuimu\Documents\motionbricks\win_miniforge\envs\motionbricks-win\python.exe C:\Users\zuimu\Documents\motionbricks\motionbricks_minimal_probe.py --repo C:\Users\zuimu\Documents\motionbricks\GR00T-WholeBodyControl-win\GR00T-WholeBodyControl
```

关键结果：

```text
pose_params: 136,588,272
root_params: 34,122,833
local_poses_input_shape: (1, 8, 303)
pred_global_poses_shape: (1, 64, 414)
pred_num_tokens: [12]
minimal_inference_ok: True
```

## 现在还没有完成的事

当前通过的是“模型能在 Windows 原生环境加载并推理”的验证。

还没有完成：

- 把路径规划项目的 `paths.json` 转成 MotionBricks 控制输入。
- 让 MotionBricks 根据路径生成真正沿路径行走的动作。
- 把 MotionBricks 输出转换成 Blender 可播放动画。
- 做最终跨平台接口封装。

## 下一步建议

下一步应该做一个 Windows 原生脚本：

```text
run_path_motionbricks_windows.py
```

它的目标是：

```text
读取 paths.json
-> 转成逐帧速度、朝向、walk/idle 控制
-> 调用官方完整 MotionBricks 推理
-> 输出 npz 或 bvh
-> Blender 导入可视化
```

第一版建议先做：

```text
idle 站立 -> 沿单人路径行走 -> idle 站立
```

不要一开始就做任意 A pose / T pose，因为 A/T pose 通常是建模绑定姿势，不是自然站立动画。
