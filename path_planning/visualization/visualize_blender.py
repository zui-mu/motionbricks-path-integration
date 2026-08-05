#!/usr/bin/env python3
"""Create a Blender 3D visualization from a path_plan paths.json file.

Run this script through Blender, not through a regular Python interpreter:

    blender --background --python visualize_blender.py -- \
        --scene complete_scene.blend --paths paths.json --output output_3d

The script opens an existing .blend room or imports an unmodified USD scene,
creates one cylinder per agent using that agent's exact planning radius,
animates all agents on one shared timeline, draws the final trajectories, and
saves a new editable .blend file. Preview and video rendering are optional
because rendering a long scene can be expensive.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


COLOR_PALETTE = (
    (0.050, 0.350, 0.900, 1.0),
    (0.900, 0.180, 0.120, 1.0),
    (0.080, 0.650, 0.280, 1.0),
    (0.950, 0.620, 0.080, 1.0),
    (0.540, 0.220, 0.780, 1.0),
    (0.000, 0.650, 0.700, 1.0),
    (0.850, 0.200, 0.550, 1.0),
    (0.450, 0.450, 0.450, 1.0),
)
EPSILON = 1e-9


@dataclass(frozen=True)
class TransformSettings:
    scale: float
    rotation_radians: float
    offset: tuple[float, float, float]
    y_up_second_axis_sign: float


@dataclass(frozen=True)
class AgentData:
    identifier: str
    radius: float
    speed: float
    height: float | None
    trajectory: tuple[dict[str, Any], ...]


def parse_cli(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open a Blender/USD scene and animate path_plan trajectories as radius-accurate cylinders."
    )
    parser.add_argument(
        "--scene",
        required=True,
        type=Path,
        help="Complete .blend/.usd/.usda/.usdc/.usdz scene file.",
    )
    parser.add_argument("--paths", required=True, type=Path, help="paths.json produced by plan_multi.py.")
    parser.add_argument("--output", required=True, type=Path, help="Folder for the .blend and rendered outputs.")
    parser.add_argument("--fps", type=int, default=30, help="Blender timeline frames per second. Default: 30.")
    parser.add_argument(
        "--person-height",
        type=float,
        default=1.70,
        help="Default cylinder height in source scene units. Default: 1.70.",
    )
    parser.add_argument(
        "--ground-mode",
        choices=("raycast", "constant"),
        default="raycast",
        help="Place agents using downward scene raycasts or a constant height. Default: raycast.",
    )
    parser.add_argument(
        "--floor-height",
        type=float,
        default=None,
        help="Constant Blender Z floor height, or raycast fallback. Default fallback: offset Z.",
    )
    parser.add_argument(
        "--floor-object",
        default=None,
        help="Optional case-insensitive substring required in the raycast floor object name.",
    )
    parser.add_argument(
        "--path-scale",
        type=float,
        default=1.0,
        help="Uniform scale applied to path coordinates, radii, and cylinder height. Default: 1.",
    )
    parser.add_argument(
        "--rotation-degrees",
        type=float,
        default=0.0,
        help="Planar rotation applied after USD axis conversion. Default: 0.",
    )
    parser.add_argument(
        "--offset",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.0, 0.0, 0.0),
        help="Blender-space XYZ offset applied to all trajectories.",
    )
    parser.add_argument(
        "--y-up-second-axis-sign",
        type=float,
        choices=(-1.0, 1.0),
        default=-1.0,
        help="Y-up USD conversion sign for the planner's Z coordinate. Default: -1.",
    )
    parser.add_argument("--path-height", type=float, default=0.025, help="Path line height above ground.")
    parser.add_argument("--path-width", type=float, default=None, help="Path line bevel radius.")
    parser.add_argument("--render-preview", action="store_true", help="Render animation_preview.png.")
    parser.add_argument("--render-video", action="store_true", help="Render the entire animation.mp4.")
    parser.add_argument(
        "--video-start-time",
        type=float,
        default=None,
        help="Optional video render start time in seconds; the saved .blend still contains the full animation.",
    )
    parser.add_argument(
        "--video-end-time",
        type=float,
        default=None,
        help="Optional video render end time in seconds; useful for a short first test.",
    )
    parser.add_argument(
        "--preview-time",
        type=float,
        default=None,
        help="Preview time in seconds. Default: 25 percent of total duration.",
    )
    parser.add_argument("--resolution-x", type=int, default=1280, help="Render width. Default: 1280.")
    parser.add_argument("--resolution-y", type=int, default=720, help="Render height. Default: 720.")
    parser.add_argument(
        "--use-scene-camera",
        action="store_true",
        help="Use the first camera imported from the scene instead of creating an overview camera.",
    )
    parser.add_argument(
        "--hide-overhead",
        action="store_true",
        help="Hide imported objects whose names contain ceiling or roof, useful for interior playback.",
    )
    parser.add_argument("--blend-name", default="scene_animation.blend", help="Saved Blender filename.")
    parser.add_argument("--video-name", default="animation.mp4", help="Rendered video filename.")
    args = parser.parse_args(argv)

    if args.fps <= 0:
        parser.error("--fps must be greater than zero.")
    if args.person_height <= 0:
        parser.error("--person-height must be greater than zero.")
    if args.path_scale <= 0:
        parser.error("--path-scale must be greater than zero.")
    if args.path_height < 0:
        parser.error("--path-height cannot be negative.")
    if args.path_width is not None and args.path_width <= 0:
        parser.error("--path-width must be greater than zero.")
    if args.resolution_x <= 0 or args.resolution_y <= 0:
        parser.error("Render resolution must be greater than zero.")
    if args.video_start_time is not None and args.video_start_time < 0:
        parser.error("--video-start-time cannot be negative.")
    if args.video_end_time is not None and args.video_end_time < 0:
        parser.error("--video-end-time cannot be negative.")
    if (
        args.video_start_time is not None
        and args.video_end_time is not None
        and args.video_end_time <= args.video_start_time
    ):
        parser.error("--video-end-time must be greater than --video-start-time.")
    return args


def blender_arguments(argv: Sequence[str]) -> list[str]:
    """Return arguments following Blender's conventional `--` separator."""
    try:
        separator = argv.index("--")
    except ValueError:
        return []
    return list(argv[separator + 1 :])


def require_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise RuntimeError(f"{label} does not exist: {resolved}")
    return resolved


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_.") or "agent"


def as_finite_pair(value: Any, label: str) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise RuntimeError(f"{label} must be a two-number JSON array.")
    pair = (float(value[0]), float(value[1]))
    if not all(math.isfinite(item) for item in pair):
        raise RuntimeError(f"{label} contains a non-finite number.")
    return pair


def load_paths(path: Path) -> tuple[dict[str, Any], tuple[AgentData, ...]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Cannot read paths JSON {path}: {error}") from error

    if not isinstance(data, dict):
        raise RuntimeError("paths.json must contain one JSON object.")
    if data.get("success") is not True:
        reason = data.get("termination_reason", "unknown")
        raise RuntimeError(f"The planning result is not successful: {reason}")
    raw_agents = data.get("agents")
    if not isinstance(raw_agents, list) or not raw_agents:
        raise RuntimeError("paths.json agents must be a non-empty array.")

    agents: list[AgentData] = []
    identifiers: set[str] = set()
    for index, raw_agent in enumerate(raw_agents):
        if not isinstance(raw_agent, dict):
            raise RuntimeError(f"agents[{index}] must be a JSON object.")
        identifier = str(raw_agent.get("id", f"agent_{index + 1}")).strip()
        if not identifier or identifier in identifiers:
            raise RuntimeError(f"Agent id is empty or duplicated: {identifier!r}")
        identifiers.add(identifier)
        radius = float(raw_agent.get("radius", 0.0))
        speed = float(raw_agent.get("speed", raw_agent.get("max_speed", 0.0)))
        raw_height = raw_agent.get("height")
        height = float(raw_height) if raw_height is not None else None
        if not math.isfinite(radius) or radius <= 0:
            raise RuntimeError(f"Agent {identifier} has an invalid radius: {radius}")
        if not math.isfinite(speed) or speed <= 0:
            raise RuntimeError(f"Agent {identifier} has an invalid speed: {speed}")
        if height is not None and (not math.isfinite(height) or height <= 0):
            raise RuntimeError(f"Agent {identifier} has an invalid optional height: {height}")

        raw_trajectory = raw_agent.get("trajectory")
        if not isinstance(raw_trajectory, list) or not raw_trajectory:
            raise RuntimeError(f"Agent {identifier} has no trajectory.")
        previous_time = -math.inf
        trajectory: list[dict[str, Any]] = []
        for record_index, raw_record in enumerate(raw_trajectory):
            if not isinstance(raw_record, dict):
                raise RuntimeError(f"Agent {identifier} trajectory[{record_index}] must be an object.")
            time_seconds = float(raw_record.get("time_seconds", math.nan))
            if not math.isfinite(time_seconds) or time_seconds < 0 or time_seconds < previous_time:
                raise RuntimeError(f"Agent {identifier} trajectory times must be finite and nondecreasing.")
            previous_time = time_seconds
            position = as_finite_pair(raw_record.get("position"), f"{identifier} trajectory position")
            velocity = as_finite_pair(raw_record.get("velocity", [0.0, 0.0]), f"{identifier} velocity")
            trajectory.append({**raw_record, "time_seconds": time_seconds, "position": position, "velocity": velocity})
        agents.append(AgentData(identifier, radius, speed, height, tuple(trajectory)))

    declared_count = data.get("agent_count")
    if declared_count is not None and int(declared_count) != len(agents):
        raise RuntimeError("agent_count does not match the number of agents.")
    return data, tuple(agents)


def validate_axes(data: dict[str, Any]) -> tuple[str, tuple[str, str]]:
    up_axis = str(data.get("up_axis", "Z")).upper()
    raw_axes = data.get("coordinate_axes", ["X", "Y"] if up_axis == "Z" else ["X", "Z"])
    if not isinstance(raw_axes, list) or len(raw_axes) != 2:
        raise RuntimeError("coordinate_axes must contain two axis names.")
    axes = (str(raw_axes[0]).upper(), str(raw_axes[1]).upper())
    expected = {"X", "Y"} if up_axis == "Z" else {"X", "Z"}
    if up_axis not in {"Y", "Z"} or set(axes) != expected:
        raise RuntimeError(f"Unsupported path coordinate axes: up={up_axis}, horizontal={axes}")
    return up_axis, axes


def source_to_blender_xy(
    position: tuple[float, float],
    up_axis: str,
    axes: tuple[str, str],
    transform: TransformSettings,
) -> tuple[float, float]:
    values = {axes[0]: position[0], axes[1]: position[1]}
    if up_axis == "Z":
        raw_x, raw_y = values["X"], values["Y"]
    else:
        raw_x = values["X"]
        raw_y = transform.y_up_second_axis_sign * values["Z"]

    scaled_x = raw_x * transform.scale
    scaled_y = raw_y * transform.scale
    cosine = math.cos(transform.rotation_radians)
    sine = math.sin(transform.rotation_radians)
    return (
        cosine * scaled_x - sine * scaled_y + transform.offset[0],
        sine * scaled_x + cosine * scaled_y + transform.offset[1],
    )


def source_vector_to_blender_xy(
    vector: tuple[float, float],
    up_axis: str,
    axes: tuple[str, str],
    transform: TransformSettings,
) -> tuple[float, float]:
    origin = source_to_blender_xy((0.0, 0.0), up_axis, axes, transform)
    endpoint = source_to_blender_xy(vector, up_axis, axes, transform)
    return endpoint[0] - origin[0], endpoint[1] - origin[1]


def sample_records(records: Sequence[dict[str, Any]], time_seconds: float) -> tuple[float, float]:
    times = [float(record["time_seconds"]) for record in records]
    upper = bisect.bisect_right(times, time_seconds)
    if upper <= 0:
        return tuple(records[0]["position"])
    if upper >= len(records):
        return tuple(records[-1]["position"])
    first = records[upper - 1]
    second = records[upper]
    duration = float(second["time_seconds"]) - float(first["time_seconds"])
    if duration <= EPSILON:
        return tuple(second["position"])
    amount = (time_seconds - float(first["time_seconds"])) / duration
    return (
        float(first["position"][0]) + (float(second["position"][0]) - float(first["position"][0])) * amount,
        float(first["position"][1]) + (float(second["position"][1]) - float(first["position"][1])) * amount,
    )


def unwrap_angle(previous: float, current: float) -> float:
    while current - previous > math.pi:
        current -= 2.0 * math.pi
    while current - previous < -math.pi:
        current += 2.0 * math.pi
    return current


def move_to_collection(obj: Any, collection: Any) -> None:
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    collection.objects.link(obj)


def clear_blender_scene(bpy: Any) -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in list(bpy.data.collections):
        if collection.users == 0:
            bpy.data.collections.remove(collection)


def remove_existing_visualization(bpy: Any) -> None:
    """Remove only visualization collections previously created by this script."""
    matches = [
        collection
        for collection in bpy.data.collections
        if collection.name == "PathPlanVisualization" or collection.name.startswith("PathPlanVisualization.")
    ]
    for collection in matches:
        for obj in list(collection.all_objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(collection)


def import_usd_scene(bpy: Any, scene_path: Path) -> list[Any]:
    supported = {".usd", ".usda", ".usdc", ".usdz"}
    if scene_path.suffix.lower() not in supported:
        raise RuntimeError(f"The first version supports USD scenes only ({', '.join(sorted(supported))}).")
    before = set(bpy.data.objects)
    bpy.ops.wm.usd_import(filepath=str(scene_path))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    if not imported:
        raise RuntimeError(f"Blender imported no objects from: {scene_path}")
    return imported


def load_complete_scene(bpy: Any, scene_path: Path) -> list[Any]:
    """Load a complete room while preserving .blend data whenever possible."""
    if scene_path.suffix.lower() == ".blend":
        current_path = Path(bpy.data.filepath).resolve() if bpy.data.filepath else None
        if current_path != scene_path.resolve():
            bpy.ops.wm.open_mainfile(filepath=str(scene_path))
        remove_existing_visualization(bpy)
        objects = list(bpy.data.objects)
        if not objects:
            raise RuntimeError(f"The Blender scene contains no objects: {scene_path}")
        return objects

    clear_blender_scene(bpy)
    return import_usd_scene(bpy, scene_path)


def object_world_bounds(objects: Iterable[Any], Vector: Any) -> tuple[float, float, float, float, float, float] | None:
    points: list[Any] = []
    for obj in objects:
        if not hasattr(obj, "bound_box"):
            continue
        try:
            points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        except (ReferenceError, TypeError):
            continue
    if not points:
        return None
    return (
        min(point.x for point in points),
        max(point.x for point in points),
        min(point.y for point in points),
        max(point.y for point in points),
        min(point.z for point in points),
        max(point.z for point in points),
    )


def infer_floor_object(objects: Iterable[Any]) -> str | None:
    """Prefer an explicitly named floor mesh over roofs, ceilings, and furniture."""
    keywords = ("floor", "ground", "walkable", "slab")
    candidates = [
        obj
        for obj in objects
        if getattr(obj, "type", None) == "MESH"
        and any(keyword in obj.name.casefold() for keyword in keywords)
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda obj: (
            0 if "floor" in obj.name.casefold() else 1,
            0 if "walkable" in obj.name.casefold() else 1,
            obj.name.casefold(),
        )
    )
    return candidates[0].name


class GroundProjector:
    def __init__(
        self,
        bpy: Any,
        Vector: Any,
        mode: str,
        floor_height: float | None,
        floor_object: str | None,
        fallback_height: float,
        scene_bounds: tuple[float, float, float, float, float, float] | None,
    ) -> None:
        self.bpy = bpy
        self.Vector = Vector
        self.mode = mode
        self.floor_height = floor_height
        self.floor_object = floor_object.casefold() if floor_object else None
        self.fallback_height = floor_height if floor_height is not None else fallback_height
        if scene_bounds:
            span = max(scene_bounds[5] - scene_bounds[4], 1.0)
            self.top = scene_bounds[5] + span + 10.0
            self.bottom = scene_bounds[4] - span - 10.0
        else:
            self.top, self.bottom = 10000.0, -10000.0
        self.depsgraph = bpy.context.evaluated_depsgraph_get()
        self.misses = 0

    def height(self, x: float, y: float) -> float:
        if self.mode == "constant":
            return self.fallback_height
        scene = self.bpy.context.scene
        origin_z = self.top
        max_attempts = 128
        hits: list[tuple[float, float, str]] = []
        for _ in range(max_attempts):
            distance = origin_z - self.bottom
            if distance <= 0:
                break
            hit, location, _normal, _face, obj, _matrix = scene.ray_cast(
                self.depsgraph,
                self.Vector((x, y, origin_z)),
                self.Vector((0.0, 0.0, -1.0)),
                distance=distance,
            )
            if not hit:
                break
            object_name = obj.name if obj is not None else ""
            if self.floor_object is not None and self.floor_object in object_name.casefold():
                return float(location.z)
            if self.floor_object is None:
                hits.append((float(location.z), abs(float(_normal.z)), object_name))
            origin_z = float(location.z) - 1e-4
        if hits:
            horizontal_hits = [item for item in hits if item[1] >= 0.80]
            candidates = horizontal_hits or hits
            return min(candidates, key=lambda item: item[0])[0]
        self.misses += 1
        return self.fallback_height


def create_material(bpy: Any, name: str, color: tuple[float, float, float, float], metallic: float = 0.0) -> Any:
    material = bpy.data.materials.new(name=name)
    material.diffuse_color = color
    material.use_nodes = True
    nodes = material.node_tree.nodes if material.node_tree else None
    if nodes:
        principled = nodes.get("Principled BSDF")
        if principled:
            principled.inputs["Base Color"].default_value = color
            principled.inputs["Roughness"].default_value = 0.38
            principled.inputs["Metallic"].default_value = metallic
    return material


def create_poly_curve(
    bpy: Any,
    collection: Any,
    name: str,
    points: Sequence[tuple[float, float, float]],
    material: Any,
    bevel_depth: float,
    cyclic: bool = False,
) -> Any:
    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 2
    curve_data.bevel_depth = bevel_depth
    curve_data.bevel_resolution = 3
    spline = curve_data.splines.new(type="POLY")
    spline.points.add(len(points) - 1)
    for point, coordinate in zip(spline.points, points):
        point.co = (*coordinate, 1.0)
    spline.use_cyclic_u = cyclic
    obj = bpy.data.objects.new(name, curve_data)
    collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def create_agent_geometry(
    bpy: Any,
    collection: Any,
    agent: AgentData,
    radius: float,
    height: float,
    material: Any,
    marker_material: Any,
) -> Any:
    label = safe_name(agent.identifier)
    root = bpy.data.objects.new(f"Agent_{label}", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = max(radius, 0.1)
    collection.objects.link(root)
    root["agent_id"] = agent.identifier
    root["planning_radius"] = agent.radius
    root["visualized_radius"] = radius
    root["input_speed"] = agent.speed

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=radius, depth=height, location=(0.0, 0.0, height / 2.0))
    body = bpy.context.active_object
    body.name = f"AgentBody_{label}"
    body.data.materials.append(material)
    move_to_collection(body, collection)
    body.parent = root

    marker_radius = max(min(radius * 0.16, height * 0.08), 0.015)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=16,
        ring_count=8,
        radius=marker_radius,
        location=(radius * 0.68, 0.0, height + marker_radius * 0.35),
    )
    marker = bpy.context.active_object
    marker.name = f"DirectionMarker_{label}"
    marker.data.materials.append(marker_material)
    move_to_collection(marker, collection)
    marker.parent = root

    ring_points = [
        (
            radius * math.cos(2.0 * math.pi * index / 64.0),
            radius * math.sin(2.0 * math.pi * index / 64.0),
            0.012,
        )
        for index in range(64)
    ]
    ring = create_poly_curve(
        bpy,
        collection,
        f"Footprint_{label}",
        ring_points,
        material,
        max(radius * 0.025, 0.006),
        cyclic=True,
    )
    ring.parent = root
    return root


def set_linear_interpolation(obj: Any) -> None:
    animation_data = obj.animation_data
    if not animation_data or not animation_data.action:
        return
    for fcurve in getattr(animation_data.action, "fcurves", ()):
        for keyframe in fcurve.keyframe_points:
            keyframe.interpolation = "LINEAR"


def trajectory_world_points(
    agent: AgentData,
    up_axis: str,
    axes: tuple[str, str],
    transform: TransformSettings,
    ground: GroundProjector,
) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for record in agent.trajectory:
        x, y = source_to_blender_xy(tuple(record["position"]), up_axis, axes, transform)
        points.append((x, y, ground.height(x, y)))
    return points


def interpolate_world_points(
    records: Sequence[dict[str, Any]],
    world_points: Sequence[tuple[float, float, float]],
    time_seconds: float,
    times: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    if times is None:
        times = [float(record["time_seconds"]) for record in records]
    upper = bisect.bisect_right(times, time_seconds)
    if upper <= 0:
        return world_points[0]
    if upper >= len(records):
        return world_points[-1]
    first_time, second_time = times[upper - 1], times[upper]
    duration = second_time - first_time
    if duration <= EPSILON:
        return world_points[upper]
    amount = (time_seconds - first_time) / duration
    first, second = world_points[upper - 1], world_points[upper]
    return tuple(first[index] + (second[index] - first[index]) * amount for index in range(3))


def initial_heading(
    agent: AgentData,
    up_axis: str,
    axes: tuple[str, str],
    transform: TransformSettings,
) -> float:
    for record in agent.trajectory:
        velocity = source_vector_to_blender_xy(tuple(record["velocity"]), up_axis, axes, transform)
        if math.hypot(*velocity) > EPSILON:
            return math.atan2(velocity[1], velocity[0])
    return 0.0


def animate_agent(
    root: Any,
    agent: AgentData,
    world_points: Sequence[tuple[float, float, float]],
    fps: int,
    end_frame: int,
    up_axis: str,
    axes: tuple[str, str],
    transform: TransformSettings,
) -> None:
    times = [float(record["time_seconds"]) for record in agent.trajectory]
    sampled = [
        interpolate_world_points(agent.trajectory, world_points, frame / fps, times)
        for frame in range(end_frame + 1)
    ]
    previous_yaw = initial_heading(agent, up_axis, axes, transform)
    root.rotation_mode = "XYZ"
    for frame, position in enumerate(sampled):
        before = sampled[max(0, frame - 1)]
        after = sampled[min(end_frame, frame + 1)]
        delta_x, delta_y = after[0] - before[0], after[1] - before[1]
        if math.hypot(delta_x, delta_y) > EPSILON:
            yaw = unwrap_angle(previous_yaw, math.atan2(delta_y, delta_x))
            previous_yaw = yaw
        else:
            yaw = previous_yaw
        root.location = position
        root.rotation_euler = (0.0, 0.0, yaw)
        root.keyframe_insert(data_path="location", frame=frame)
        root.keyframe_insert(data_path="rotation_euler", frame=frame)
    set_linear_interpolation(root)


def ensure_lighting(bpy: Any, collection: Any) -> None:
    if not any(obj.type == "LIGHT" for obj in bpy.data.objects):
        light_data = bpy.data.lights.new(name="PathPlanSun", type="SUN")
        light_data.energy = 2.0
        light = bpy.data.objects.new("PathPlanSun", light_data)
        collection.objects.link(light)
        light.rotation_euler = (math.radians(35.0), 0.0, math.radians(30.0))
    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("PathPlanWorld")
        bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background") if world.node_tree else None
    if background:
        background.inputs["Color"].default_value = (0.045, 0.055, 0.070, 1.0)
        background.inputs["Strength"].default_value = 0.45


def hide_overhead_objects(objects: Iterable[Any]) -> list[str]:
    hidden: list[str] = []
    for obj in objects:
        name = obj.name.casefold()
        if "ceiling" in name or "roof" in name:
            obj.hide_viewport = True
            obj.hide_render = True
            hidden.append(obj.name)
    return hidden


def create_overview_camera(
    bpy: Any,
    collection: Any,
    Vector: Any,
    path_bounds: tuple[float, float, float, float, float, float],
) -> Any:
    min_x, max_x, min_y, max_y, min_z, max_z = path_bounds
    center = Vector(((min_x + max_x) / 2.0, (min_y + max_y) / 2.0, (min_z + max_z) / 2.0))
    span_x, span_y = max_x - min_x, max_y - min_y
    span = max(span_x, span_y, 2.0)
    camera_data = bpy.data.cameras.new("PathPlanOverviewCamera")
    camera = bpy.data.objects.new("PathPlanOverviewCamera", camera_data)
    collection.objects.link(camera)
    # Place the camera inside the room, below a typical ceiling, so a roof does
    # not occlude the paths. Users can still orbit around the scene in Blender.
    camera_height = max(min_z + 1.35, min_z + span * 0.30)
    camera.location = center + Vector((span * 0.34, -span * 0.30, camera_height - center.z))
    target = Vector((center.x, center.y, min_z + max(0.45, span * 0.08)))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.lens = 42.0
    camera_data.clip_start = max(span / 10000.0, 0.01)
    camera_data.clip_end = max(span * 20.0, 1000.0)
    bpy.context.scene.camera = camera
    return camera


def bounds_from_points(points: Sequence[tuple[float, float, float]]) -> tuple[float, float, float, float, float, float]:
    return (
        min(point[0] for point in points),
        max(point[0] for point in points),
        min(point[1] for point in points),
        max(point[1] for point in points),
        min(point[2] for point in points),
        max(point[2] for point in points),
    )


def configure_render(bpy: Any, args: argparse.Namespace, output: Path) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = args.resolution_x
    scene.render.resolution_y = args.resolution_y
    scene.render.resolution_percentage = 100
    for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output / "animation_preview.png")


def render_outputs(bpy: Any, args: argparse.Namespace, output: Path, total_time: float) -> None:
    scene = bpy.context.scene
    if args.render_preview:
        preview_time = args.preview_time if args.preview_time is not None else total_time * 0.25
        preview_time = min(max(preview_time, 0.0), total_time)
        scene.frame_set(round(preview_time * args.fps))
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(output / "animation_preview.png")
        print(f"Rendering preview: {scene.render.filepath}")
        bpy.ops.render.render(write_still=True)

    if args.render_video:
        video_path = output / args.video_name
        full_start, full_end = scene.frame_start, scene.frame_end
        requested_start = args.video_start_time if args.video_start_time is not None else 0.0
        requested_end = args.video_end_time if args.video_end_time is not None else total_time
        requested_start = min(max(requested_start, 0.0), total_time)
        requested_end = min(max(requested_end, requested_start), total_time)
        scene.frame_start = max(full_start, int(math.floor(requested_start * args.fps)))
        scene.frame_end = min(full_end, int(math.ceil(requested_end * args.fps)))
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
        scene.render.filepath = str(video_path)
        print(
            f"Rendering frames {scene.frame_start} to {scene.frame_end} "
            f"({scene.frame_end - scene.frame_start + 1} frames): {video_path}"
        )
        try:
            bpy.ops.render.render(animation=True)
        finally:
            scene.frame_start, scene.frame_end = full_start, full_end


def write_report(
    output: Path,
    args: argparse.Namespace,
    data: dict[str, Any],
    agents: Sequence[AgentData],
    ground: GroundProjector,
    blend_path: Path,
) -> dict[str, Any]:
    report = {
        "scene": str(args.scene),
        "paths": str(args.paths),
        "blend_file": str(blend_path),
        "agent_count": len(agents),
        "agents": [
            {"id": agent.identifier, "radius": agent.radius, "speed": agent.speed, "height": agent.height}
            for agent in agents
        ],
        "up_axis": data.get("up_axis"),
        "coordinate_axes": data.get("coordinate_axes"),
        "fps": args.fps,
        "total_time_seconds": float(data.get("total_time_seconds", 0.0)),
        "ground_mode": args.ground_mode,
        "floor_object_filter": args.floor_object,
        "ground_raycast_misses": ground.misses,
        "path_scale": args.path_scale,
        "rotation_degrees": args.rotation_degrees,
        "offset": list(args.offset),
        "hide_overhead": args.hide_overhead,
        "video_start_time": args.video_start_time,
        "video_end_time": args.video_end_time,
    }
    (output / "visualization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def run_in_blender(args: argparse.Namespace) -> None:
    try:
        import bpy  # type: ignore
        from mathutils import Vector  # type: ignore
    except ImportError as error:
        raise RuntimeError(
            "Blender Python modules are unavailable. Run with: blender --python visualize_blender.py -- ..."
        ) from error

    args.scene = require_file(args.scene, "Scene file")
    args.paths = require_file(args.paths, "paths.json")
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    blend_path = (args.output / args.blend_name).resolve()
    if args.scene.suffix.lower() == ".blend" and blend_path == args.scene:
        raise RuntimeError("The output .blend path must differ from the source room .blend path.")
    data, agents = load_paths(args.paths)
    up_axis, axes = validate_axes(data)
    transform = TransformSettings(
        scale=args.path_scale,
        rotation_radians=math.radians(args.rotation_degrees),
        offset=tuple(float(value) for value in args.offset),
        y_up_second_axis_sign=args.y_up_second_axis_sign,
    )
    total_time = max(float(agent.trajectory[-1]["time_seconds"]) for agent in agents)
    end_frame = int(math.ceil(total_time * args.fps))

    imported = load_complete_scene(bpy, args.scene)
    imported_bounds = object_world_bounds(imported, Vector)
    visualization = bpy.data.collections.new("PathPlanVisualization")
    bpy.context.scene.collection.children.link(visualization)
    floor_object = args.floor_object or infer_floor_object(imported)
    args.floor_object = floor_object
    if floor_object:
        print(f"Using floor object filter: {floor_object}")
    else:
        print("No named floor object found; selecting the lowest horizontal raycast surface.")
    ground = GroundProjector(
        bpy,
        Vector,
        args.ground_mode,
        args.floor_height,
        floor_object,
        float(args.offset[2]),
        imported_bounds,
    )
    hidden_overhead = hide_overhead_objects(imported) if args.hide_overhead else []
    if hidden_overhead:
        print(f"Hidden overhead objects: {', '.join(hidden_overhead)}")

    marker_material = create_material(bpy, "PathPlanDirectionMarker", (0.95, 0.95, 0.95, 1.0), metallic=0.1)
    all_world_points: list[tuple[float, float, float]] = []
    for index, agent in enumerate(agents):
        color = COLOR_PALETTE[index % len(COLOR_PALETTE)]
        label = safe_name(agent.identifier)
        material = create_material(bpy, f"AgentMaterial_{label}", color, metallic=0.05)
        world_points = trajectory_world_points(agent, up_axis, axes, transform, ground)
        all_world_points.extend(world_points)
        radius = agent.radius * args.path_scale
        height = (agent.height if agent.height is not None else args.person_height) * args.path_scale
        line_width = args.path_width if args.path_width is not None else max(radius * 0.055, 0.01)
        path_points = [(x, y, z + args.path_height) for x, y, z in world_points]
        create_poly_curve(
            bpy,
            visualization,
            f"Trajectory_{label}",
            path_points,
            material,
            line_width,
        )
        root = create_agent_geometry(bpy, visualization, agent, radius, height, material, marker_material)
        animate_agent(root, agent, world_points, args.fps, end_frame, up_axis, axes, transform)

    scene = bpy.context.scene
    scene.render.fps = args.fps
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = end_frame
    scene.frame_set(0)

    ensure_lighting(bpy, visualization)
    if args.use_scene_camera:
        cameras = [obj for obj in imported if obj.type == "CAMERA"]
        if not cameras:
            raise RuntimeError("--use-scene-camera was requested, but the USD scene contains no camera.")
        scene.camera = cameras[0]
    else:
        create_overview_camera(bpy, visualization, Vector, bounds_from_points(all_world_points))
    configure_render(bpy, args, args.output)

    report = write_report(args.output, args, data, agents, ground, blend_path)
    text_block = bpy.data.texts.new("PathPlanVisualizationReport.json")
    text_block.write(json.dumps(report, ensure_ascii=False, indent=2))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved editable Blender scene: {blend_path}")
    if ground.misses:
        print(
            f"Warning: {ground.misses} ground raycasts missed. "
            f"Fallback height {ground.fallback_height:g} was used."
        )
    render_outputs(bpy, args, args.output, total_time)
    scene.frame_set(0)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))


def main(argv: Sequence[str] | None = None) -> int:
    arguments = blender_arguments(sys.argv) if argv is None else list(argv)
    args = parse_cli(arguments)
    try:
        run_in_blender(args)
    except Exception as error:
        print(f"3D visualization failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
