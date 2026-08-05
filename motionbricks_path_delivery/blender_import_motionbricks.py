"""Import a motionbricks-path-animation-v1 NPZ into Blender.

Run inside Blender's Scripting workspace, or from the command line:

    blender --background --python blender_import_motionbricks.py -- animation.npz output.blend

If the NPZ metadata contains a source USD floor path, the script will try to
import that floor scene automatically. A manual override is also available:

    blender --background --python blender_import_motionbricks.py -- animation.npz output.blend --ground-usdc floor.usdc

To preserve an existing Blender scene (for example a room model), pass:

    blender --background --python blender_import_motionbricks.py -- animation.npz output.blend --base-blend room_true.blend

The script creates a 34-bone armature, bakes the model-generated transforms,
and adds planned/actual trajectory curves for validation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
import numpy as np


def _arguments() -> tuple[Path, Path | None, Path | None, Path | None]:
    argv = sys.argv
    if "--" not in argv or len(argv[argv.index("--") + 1 :]) < 1:
        raise SystemExit(
            "Usage: blender --background --python blender_import_motionbricks.py "
            "-- animation.npz [output.blend] [--ground-usdc floor.usdc]"
        )
    values = argv[argv.index("--") + 1 :]
    ground_usdc = None
    base_blend = None
    if "--ground-usdc" in values:
        flag_index = values.index("--ground-usdc")
        if flag_index + 1 >= len(values):
            raise SystemExit("--ground-usdc requires a path argument")
        ground_usdc = Path(values[flag_index + 1]).expanduser().resolve()
        del values[flag_index : flag_index + 2]
    if "--base-blend" in values:
        flag_index = values.index("--base-blend")
        if flag_index + 1 >= len(values):
            raise SystemExit("--base-blend requires a path argument")
        base_blend = Path(values[flag_index + 1]).expanduser().resolve()
        del values[flag_index : flag_index + 2]
    source = Path(values[0]).expanduser().resolve()
    output = Path(values[1]).expanduser().resolve() if len(values) >= 2 else None
    return source, output, ground_usdc, base_blend


def _import_usd_scene(usdc_path: Path) -> None:
    if not usdc_path.is_file():
        raise FileNotFoundError(usdc_path)
    if hasattr(bpy.ops.wm, "usd_import"):
        bpy.ops.wm.usd_import(filepath=str(usdc_path))
        return
    if hasattr(bpy.ops, "import_scene") and hasattr(bpy.ops.import_scene, "usd"):
        bpy.ops.import_scene.usd(filepath=str(usdc_path))
        return
    raise RuntimeError("This Blender build does not expose a USD import operator")


def _resolve_ground_usdc(metadata: dict, explicit_ground_usdc: Path | None) -> Path | None:
    if explicit_ground_usdc is not None:
        return explicit_ground_usdc

    source_usd = metadata.get("source_usd_file")
    if source_usd:
        candidate = Path(str(source_usd)).expanduser().resolve()
        if candidate.is_file():
            return candidate

    source_paths_json = metadata.get("source_paths_json")
    if source_paths_json:
        paths_json = Path(str(source_paths_json)).expanduser().resolve()
        if paths_json.is_file():
            with paths_json.open("r", encoding="utf-8-sig") as handle:
                document = json.load(handle)
            candidate = document.get("usd_file")
            if candidate:
                candidate_path = Path(str(candidate)).expanduser().resolve()
                if candidate_path.is_file():
                    return candidate_path
    return None


def _clean_scene() -> None:
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.armatures, bpy.data.curves, bpy.data.materials):
        for block in list(collection):
            if block.users == 0:
                collection.remove(block)


def _clean_motionbricks_objects() -> None:
    names = {"Planned_Path", "MotionBricks_Control_Path", "MotionBricks_Root_Path", "Ground"}
    targets = [
        obj
        for obj in list(bpy.data.objects)
        if obj.name in names or obj.name.startswith("MotionBricks_G1")
    ]
    for obj in targets:
        bpy.data.objects.remove(obj, do_unlink=True)


def _open_base_blend(base_blend: Path) -> None:
    if not base_blend.is_file():
        raise FileNotFoundError(base_blend)
    bpy.ops.wm.open_mainfile(filepath=str(base_blend))
    print(f"base_blend_opened: {base_blend}")


def _material(name: str, color: tuple[float, float, float, float]):
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    return material


def _curve(name: str, points: np.ndarray, color, bevel_depth: float = 0.012):
    if len(points) < 2:
        return None
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 1
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 2
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for point, coordinate in zip(spline.points, points):
        point.co = (float(coordinate[0]), float(coordinate[1]), float(coordinate[2]), 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(_material(name + "_material", color))
    return obj


def _bone_tail(joint_index: int, positions: np.ndarray, parents: np.ndarray) -> np.ndarray:
    head = positions[joint_index]
    children = np.flatnonzero(parents == joint_index)
    if len(children):
        direction = positions[children].mean(axis=0) - head
    elif parents[joint_index] >= 0:
        direction = head - positions[parents[joint_index]]
    else:
        direction = np.asarray([0.0, 0.0, 0.12], dtype=np.float32)
    length = float(np.linalg.norm(direction))
    if length < 1e-4:
        direction = np.asarray([0.0, 0.0, 0.06], dtype=np.float32)
    elif length > 0.25:
        direction = direction / length * 0.25
    return head + direction


def _create_armature(
    names: list[str],
    parents: np.ndarray,
    rest_positions: np.ndarray,
    object_name: str = "MotionBricks_G1",
    parent_bones: bool = False,
):
    armature = bpy.data.armatures.new("MotionBricks_G1_Armature")
    obj = bpy.data.objects.new(object_name, armature)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    obj.show_in_front = True
    obj.data.display_type = "OCTAHEDRAL"

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = []
    for index, name in enumerate(names):
        bone = armature.edit_bones.new(name)
        bone.head = Vector(rest_positions[index].tolist())
        bone.tail = Vector(_bone_tail(index, rest_positions, parents).tolist())
        edit_bones.append(bone)
    for index, parent_index in enumerate(parents):
        if parent_bones and parent_index >= 0:
            edit_bones[index].parent = edit_bones[int(parent_index)]
            edit_bones[index].use_connect = False
    bpy.ops.object.mode_set(mode="POSE")
    for pose_bone in obj.pose.bones:
        pose_bone.rotation_mode = "QUATERNION"
    bpy.ops.object.mode_set(mode="OBJECT")
    for index, name in enumerate(names):
        obj.data.bones[name]["motionbricks_parent"] = int(parents[index])
    return obj


def _matrix_from_numpy(rotation: np.ndarray, position: np.ndarray) -> Matrix:
    matrix = Matrix.Identity(4)
    for row in range(3):
        for column in range(3):
            matrix[row][column] = float(rotation[row, column])
        matrix[row][3] = float(position[row])
    return matrix


def _matrix_from_head_tail(head: np.ndarray, tail: np.ndarray) -> Matrix:
    head_vector = Vector(head.tolist())
    tail_vector = Vector(tail.tolist())
    direction = tail_vector - head_vector
    if direction.length < 1e-5:
        direction = Vector((0.0, 0.0, 0.06))
    rotation = direction.to_track_quat("Y", "Z").to_matrix().to_4x4()
    rotation.translation = head_vector
    return rotation


def _frame_tails(positions: np.ndarray, parents: np.ndarray) -> np.ndarray:
    tails = np.empty_like(positions)
    for index in range(len(positions)):
        tails[index] = _bone_tail(index, positions, parents)
    return tails


def _bake_armature(
    obj,
    positions: np.ndarray,
    rotations: np.ndarray,
    frame_step: int,
) -> int:
    names = [bone.name for bone in obj.data.bones]
    parents = np.asarray([obj.data.bones[name].get("motionbricks_parent", -1) for name in names], dtype=np.int32)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    last_frame = 1
    for source_frame in range(0, positions.shape[0], frame_step):
        blender_frame = source_frame // frame_step + 1
        bpy.context.scene.frame_set(blender_frame)
        tails = _frame_tails(positions[source_frame], parents)
        for index, name in enumerate(names):
            obj.pose.bones[name].matrix = _matrix_from_head_tail(positions[source_frame, index], tails[index])
        bpy.context.view_layer.update()
        for name in names:
            pose_bone = obj.pose.bones[name]
            pose_bone.keyframe_insert("location", frame=blender_frame, group=name)
            pose_bone.keyframe_insert("rotation_quaternion", frame=blender_frame, group=name)
            pose_bone.keyframe_insert("scale", frame=blender_frame, group=name)
        last_frame = blender_frame
    bpy.ops.object.mode_set(mode="OBJECT")
    return last_frame


def main() -> None:
    source, output, explicit_ground_usdc, base_blend = _arguments()
    if not source.is_file():
        raise FileNotFoundError(source)
    data = np.load(source, allow_pickle=False)
    metadata = json.loads(str(data["metadata_json"].item()))
    if metadata.get("format") != "motionbricks-path-animation-v1":
        raise ValueError("Unsupported NPZ format")

    names = [str(value) for value in data["joint_names"].tolist()]
    parents = data["joint_parents"].astype(np.int32)
    # New files carry both the model-local representation and the same motion
    # restored to the planner/world origin. Keep compatibility with old NPZs.
    positions = data["joint_positions_world"].astype(np.float32) if "joint_positions_world" in data else data["joint_positions"].astype(np.float32)
    rotations = data["joint_rotations"].astype(np.float32)
    planned_xy = data["planned_positions_world_xy"].astype(np.float32) if "planned_positions_world_xy" in data else data["planned_positions_xy"].astype(np.float32)
    control_xy = (
        data["control_plan_positions_world_xy"].astype(np.float32)
        if "control_plan_positions_world_xy" in data
        else planned_xy
    )
    qpos = data["qpos_world"].astype(np.float32) if "qpos_world" in data else data["qpos"].astype(np.float32)
    source_fps = int(data["fps"].item())

    if positions.shape != (len(qpos), len(names), 3):
        raise ValueError(f"Unexpected joint_positions shape: {positions.shape}")
    if rotations.shape != (len(qpos), len(names), 3, 3):
        raise ValueError(f"Unexpected joint_rotations shape: {rotations.shape}")

    if base_blend is not None:
        _open_base_blend(base_blend)
        _clean_motionbricks_objects()
    else:
        _clean_scene()
    scene = bpy.context.scene
    scene.render.fps = source_fps
    scene.frame_start = 1

    ground_usdc = _resolve_ground_usdc(metadata, explicit_ground_usdc)
    ground_imported = False
    should_import_ground = base_blend is None or explicit_ground_usdc is not None
    if should_import_ground and ground_usdc is not None:
        try:
            _import_usd_scene(ground_usdc)
            ground_imported = True
            print(f"ground_usdc_imported: {ground_usdc}")
        except Exception as exc:
            print(f"ground_usdc_import_failed: {ground_usdc} ({exc})")

    rig = _create_armature(names, parents, positions[0])
    last_frame = _bake_armature(rig, positions, rotations, frame_step=1)
    scene.frame_end = last_frame

    planned_xyz = np.column_stack([planned_xy, np.full(len(planned_xy), 0.01, dtype=np.float32)])
    control_xyz = np.column_stack([control_xy, np.full(len(control_xy), 0.018, dtype=np.float32)])
    actual_xyz = qpos[:, :3].copy()
    actual_xyz[:, 2] = 0.025
    _curve("Planned_Path", planned_xyz, (0.05, 0.35, 1.0, 1.0), bevel_depth=0.015)
    _curve("MotionBricks_Control_Path", control_xyz, (0.1, 0.85, 0.35, 1.0), bevel_depth=0.012)
    _curve("MotionBricks_Root_Path", actual_xyz, (1.0, 0.12, 0.05, 1.0), bevel_depth=0.011)

    if not ground_imported:
        all_ground_points = np.vstack([planned_xyz[:, :2], actual_xyz[:, :2]])
        ground_min = all_ground_points.min(axis=0)
        ground_max = all_ground_points.max(axis=0)
        ground_center = (ground_min + ground_max) * 0.5
        ground_size = max(float(np.max(ground_max - ground_min)) + 4.0, 10.0)
        bpy.ops.mesh.primitive_plane_add(
            size=ground_size,
            location=(float(ground_center[0]), float(ground_center[1]), -0.005),
        )
        floor = bpy.context.object
        floor.name = "Ground"
        floor.data.materials.append(_material("Ground_material", (0.12, 0.14, 0.16, 1.0)))

    scene["motionbricks_metadata_json"] = json.dumps(metadata, ensure_ascii=False)
    if base_blend is not None:
        scene["motionbricks_base_blend"] = str(base_blend)
    if ground_usdc is not None:
        scene["motionbricks_ground_usdc"] = str(ground_usdc)
    scene.frame_set(1)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(output))
        print(f"saved_blend: {output}")
    print(f"source_npz: {source}")
    print(f"frames: {len(qpos)}, joints: {len(names)}, fps: {source_fps}")
    print("blender_import_ok: True")


if __name__ == "__main__":
    main()
