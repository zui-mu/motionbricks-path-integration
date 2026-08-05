"""Import all MotionBricks agent NPZ files into one Blender scene.

The NPZ files are produced by run_motionbricks_multi_agent.py. Every rig is
the official MotionBricks output for one planner agent, and all trajectories
are restored to planner/world coordinates before import.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import bpy
import numpy as np

# Blender's background Python does not always add the executed script's
# directory to sys.path. The single-agent importer is our shared implementation
# for armature creation and baking, so make that local import explicit.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import blender_import_motionbricks as single


def _arguments() -> tuple[Path, Path, Path | None, Path | None]:
    values = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not values:
        raise SystemExit(
            "Usage: blender --background --python blender_import_motionbricks_multi.py "
            "-- NPZ_DIR output.blend [--ground-usdc floor.usdc] [--base-blend scene.blend]"
        )
    ground_usdc = None
    base_blend = None
    clean = []
    index = 0
    while index < len(values):
        value = values[index]
        if value == "--ground-usdc":
            ground_usdc = Path(values[index + 1]).expanduser().resolve()
            index += 2
        elif value == "--base-blend":
            base_blend = Path(values[index + 1]).expanduser().resolve()
            index += 2
        else:
            clean.append(value)
            index += 1
    if len(clean) < 2:
        raise SystemExit("NPZ_DIR and output.blend are required")
    return Path(clean[0]).expanduser().resolve(), Path(clean[1]).expanduser().resolve(), ground_usdc, base_blend


def _load_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    metadata = __import__("json").loads(str(data["metadata_json"].item()))
    if metadata.get("format") != "motionbricks-path-animation-v1":
        raise ValueError(f"Unsupported NPZ format: {path}")
    positions = data["joint_positions_world"].astype(np.float32) if "joint_positions_world" in data else data["joint_positions"].astype(np.float32)
    planned = data["planned_positions_world_xy"].astype(np.float32) if "planned_positions_world_xy" in data else data["planned_positions_xy"].astype(np.float32)
    control = (
        data["control_plan_positions_world_xy"].astype(np.float32)
        if "control_plan_positions_world_xy" in data
        else planned
    )
    qpos = data["qpos_world"].astype(np.float32) if "qpos_world" in data else data["qpos"].astype(np.float32)
    keypoints = (
        data["path_constraint_keypoint_world_xy"].astype(np.float32)
        if "path_constraint_keypoint_world_xy" in data
        else np.empty((0, 2), dtype=np.float32)
    )
    return {
        "path": path,
        "metadata": metadata,
        "names": [str(value) for value in data["joint_names"].tolist()],
        "parents": data["joint_parents"].astype(np.int32),
        "positions": positions,
        "rotations": data["joint_rotations"].astype(np.float32),
        "planned": planned,
        "control": control,
        "keypoints": keypoints,
        "qpos": qpos,
        "fps": int(data["fps"].item()),
    }


def _remove_previous() -> None:
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    targets = [
        obj
        for obj in list(bpy.data.objects)
        if obj.name.startswith("MotionBricks_G1")
        or obj.name.startswith("Planned_Path_")
        or obj.name.startswith("MotionBricks_Control_Path_")
        or obj.name.startswith("MotionBricks_Root_Path_")
        or obj.name.startswith("MotionBricks_Keypoint_")
    ]
    for obj in targets:
        bpy.data.objects.remove(obj, do_unlink=True)


def _bake(obj, positions: np.ndarray, rotations: np.ndarray) -> int:
    return single._bake_armature(obj, positions, rotations, frame_step=1)


def _set_scene_animation_range(*, fps: int, last_frame: int) -> None:
    """Make the saved blend open as an animation, not a static 0..0 scene.

    Some base .blend files carry a zero-length timeline. The armature actions
    are still baked correctly, but if the scene range is left at 0..0 Blender's
    timeline looks static when the file is opened. Set every scene explicitly
    right before saving so the imported multi-agent animation is immediately
    playable.
    """
    last_frame = max(1, int(last_frame))
    for scene in bpy.data.scenes:
        scene.render.fps = int(fps)
        scene.frame_start = 1
        scene.frame_end = last_frame
        scene.frame_preview_start = 1
        scene.frame_preview_end = last_frame
        scene.use_preview_range = False
        scene.frame_set(1)


def main() -> None:
    npz_dir, output, explicit_ground, base_blend = _arguments()
    files = sorted(npz_dir.glob("motionbricks_*_full.npz"))
    if not files:
        raise FileNotFoundError(f"No motionbricks_*_full.npz files in {npz_dir}")
    records = [_load_npz(path) for path in files]
    if base_blend is not None:
        single._open_base_blend(base_blend)
        _remove_previous()
    else:
        single._clean_scene()
    fps = records[0]["fps"]
    last_frame = max(record["positions"].shape[0] for record in records)
    _set_scene_animation_range(fps=fps, last_frame=last_frame)
    scene = bpy.context.scene

    ground = explicit_ground
    if ground is None:
        ground = single._resolve_ground_usdc(records[0]["metadata"], None)
    ground_imported = False
    if base_blend is None or explicit_ground is not None:
        if ground is not None:
            try:
                single._import_usd_scene(ground)
                ground_imported = True
                print(f"ground_usdc_imported: {ground}")
            except Exception as exc:
                print(f"ground_usdc_import_failed: {ground} ({exc})")

    for index, record in enumerate(records, start=1):
        agent_id = str(record["metadata"].get("agent_id", index))
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in agent_id)
        object_name = f"MotionBricks_G1_{safe}"
        rig = single._create_armature(record["names"], record["parents"], record["positions"][0], object_name=object_name)
        _bake(rig, record["positions"], record["rotations"])
        planned_xyz = np.column_stack([record["planned"], np.full(len(record["planned"]), 0.01, dtype=np.float32)])
        control_xyz = np.column_stack([record["control"], np.full(len(record["control"]), 0.018, dtype=np.float32)])
        actual_xyz = record["qpos"][:, :3].copy()
        actual_xyz[:, 2] = 0.025
        single._curve(f"Planned_Path_{safe}", planned_xyz, (0.05, 0.35, 1.0, 1.0), bevel_depth=0.012)
        single._curve(f"MotionBricks_Control_Path_{safe}", control_xyz, (0.1, 0.85, 0.35, 1.0), bevel_depth=0.010)
        single._curve(f"MotionBricks_Root_Path_{safe}", actual_xyz, (1.0, 0.12, 0.05, 1.0), bevel_depth=0.009)
        keypoint_material = single._material(f"MotionBricks_Keypoint_{safe}_material", (1.0, 0.82, 0.08, 1.0))
        for keypoint_index, xy in enumerate(record["keypoints"], start=1):
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=16,
                ring_count=8,
                radius=0.055,
                location=(float(xy[0]), float(xy[1]), 0.075),
            )
            marker = bpy.context.object
            marker.name = f"MotionBricks_Keypoint_{safe}_{keypoint_index}"
            marker.data.materials.append(keypoint_material)
        print(f"agent_imported: {agent_id}, frames={record['positions'].shape[0]}")

    if not ground_imported and ground is None:
        points = np.vstack([r["planned"] for r in records])
        xyz = np.column_stack([points, np.full(len(points), -0.005, dtype=np.float32)])
        min_xy, max_xy = xyz[:, :2].min(0), xyz[:, :2].max(0)
        center = (min_xy + max_xy) * 0.5
        size = max(float(np.max(max_xy - min_xy)) + 4.0, 10.0)
        bpy.ops.mesh.primitive_plane_add(size=size, location=(float(center[0]), float(center[1]), -0.005))
        floor = bpy.context.object
        floor.name = "Ground"
        floor.data.materials.append(single._material("Ground_material", (0.12, 0.14, 0.16, 1.0)))

    scene["motionbricks_multi_agent_count"] = len(records)
    scene["motionbricks_source_npz_dir"] = str(npz_dir)
    scene["motionbricks_coordinate_mode"] = "world_coordinates_restored_from_planner_origin"
    _set_scene_animation_range(fps=fps, last_frame=last_frame)
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print(f"saved_blend: {output}")
    print(f"agent_count: {len(records)}")
    print(f"frame_range: {bpy.context.scene.frame_start}..{bpy.context.scene.frame_end}")
    print("blender_multi_agent_import_ok: True")


if __name__ == "__main__":
    main()
