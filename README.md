# MotionBricks Path Integration

This repository contains the project-owned code that connects a multi-agent
path planner to NVIDIA MotionBricks and exports the generated G1 motion to
Blender.

## Pipeline

```text
walkable scene / scenario
  -> path_planning: static path planning and visualization
  -> paths.json
  -> motionbricks_path_delivery: path adapter, safety controller,
     MotionBricks inference and multi-agent coordination
  -> NPZ motion output
  -> Blender Python importer
  -> animated Blender scene
```

## Repository boundaries

The repository contains our adapter, planner, tests and Blender import scripts.
The official MotionBricks source, checkpoints, Conda environments, scene files
and generated test outputs are intentionally not committed. They must be
installed or supplied separately according to the setup instructions in
`motionbricks_path_delivery/README_CN.md`.

## Main directories

- `path_planning/`: static path planner, scenario editor, planner tests and
  planner-side visualization.
- `motionbricks_path_delivery/`: MotionBricks path adapter, safety layer,
  single/multi-agent runners, diagnostics and Blender importers.
- `motionbricks_*_probe.py`: small environment and decoder verification tools.

## Collaboration

Create a feature branch before changing code:

```powershell
git pull --rebase origin main
git switch -c feature/short-description
```

Run the relevant tests, review the diff, then commit and push the branch:

```powershell
git status
git diff
git add path_planning motionbricks_path_delivery
git commit -m "Describe the change"
git push -u origin feature/short-description
```

Merge changes into `main` through a GitHub Pull Request. Do not commit model
weights, local absolute paths, generated animations or private scene files.

The established default is `offline_iterative`. An experimental synchronized
controller is available through `--runtime-mode realtime_tick`; it updates all
agent controls on one 30 FPS simulation clock while preserving independent
official MotionBricks contexts. This describes the control architecture, not a
guarantee that every multi-agent GPU workload runs faster than wall-clock time.

Run the synchronized controller through the established multi-agent entry point:

```powershell
python motionbricks_path_delivery/run_motionbricks_multi_agent.py `
  --runtime-mode realtime_tick `
  --paths path/to/paths.json `
  --output-dir path/to/output `
  --repo path/to/GR00T-WholeBodyControl `
  --device cuda
```

The tick supervisor reserves predicted conflict zones and smoothly slows the
yielding agent. It does not edit generated poses, roots or headings. Always
inspect the generated safety report: the controller cannot repair a planner
route whose static corridor is already narrower than the required body radius.
