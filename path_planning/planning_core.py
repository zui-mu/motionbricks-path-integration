#!/usr/bin/env python3
"""Shared USD floor, grid-search, and collision-geometry utilities.

The USD file should contain the floor surface with obstacle areas removed.
Coordinates use X/Z for a Y-up stage and X/Y for a Z-up stage.
"""

from __future__ import annotations

import heapq
import math
import os
import shutil
import subprocess
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


EPSILON = 1e-9
DEFAULT_MAX_CELLS = 4_000_000

Cell = tuple[int, int]
Point = tuple[float, float]
MotionConstraint = tuple[int, Cell, Cell]


@dataclass(frozen=True)
class FloorTriangles:
    """Projected horizontal floor triangles and information for the result."""

    triangles: np.ndarray  # (n, 3, 2), in the stage's horizontal coordinates
    up_axis: str
    horizontal_axes: tuple[str, str]
    source_meshes: list[str]


def configure_openusd_dlls() -> None:
    """Make a common standalone OpenUSD Windows installation discoverable."""
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    candidates = [os.environ.get("OPENUSD_BIN"), os.environ.get("USD_BIN")]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            try:
                os.add_dll_directory(candidate)
            except OSError:
                pass


def polygon_signed_area(points: np.ndarray) -> float:
    """Return the signed area of one simple 2D polygon ring."""
    return float(np.dot(points[:, 0], np.roll(points[:, 1], -1)) - np.dot(points[:, 1], np.roll(points[:, 0], -1))) / 2.0


def polygon_normal(points: np.ndarray) -> np.ndarray:
    """Calculate a polygon normal without assuming its first three points form a triangle."""
    shifted = np.roll(points, -1, axis=0)
    return np.array(
        [
            np.sum((points[:, 1] - shifted[:, 1]) * (points[:, 2] + shifted[:, 2])),
            np.sum((points[:, 2] - shifted[:, 2]) * (points[:, 0] + shifted[:, 0])),
            np.sum((points[:, 0] - shifted[:, 0]) * (points[:, 1] + shifted[:, 1])),
        ],
        dtype=float,
    )


def triangulate_polygon(points: np.ndarray, face_label: str) -> np.ndarray:
    """Triangulate a convex or concave 2D face and validate its covered area."""
    if len(points) < 3:
        return np.empty((0, 3, 2), dtype=float)
    if len(points) == 3:
        return points.reshape(1, 3, 2)
    try:
        import mapbox_earcut
    except ImportError as error:
        raise RuntimeError(
            "Complex USD faces require mapbox-earcut. Install dependencies with: pip install -r requirements.txt"
        ) from error

    vertices = np.ascontiguousarray(points, dtype=np.float64)
    ring_end_indices = np.asarray([len(vertices)], dtype=np.uint32)
    local_indices = mapbox_earcut.triangulate_float64(vertices, ring_end_indices)
    if len(local_indices) == 0 or len(local_indices) % 3:
        raise RuntimeError(f"Earcut could not triangulate {face_label}.")
    triangles = vertices[local_indices].reshape(-1, 3, 2)
    expected_area = abs(polygon_signed_area(vertices))
    actual_area = float(np.abs([signed_area(triangle) for triangle in triangles]).sum())
    relative_error = abs(actual_area - expected_area) / max(expected_area, EPSILON)
    if expected_area <= EPSILON or relative_error > 1e-6:
        raise RuntimeError(
            f"Triangulation validation failed for {face_label}: area error is {relative_error:.3g}. "
            "The face may be self-intersecting or degenerate."
        )
    return triangles


def project_horizontal_faces(
    points: np.ndarray,
    face_counts: Iterable[int],
    face_indices: Iterable[int],
    up_index: int,
    mesh_label: str,
) -> np.ndarray:
    """Project horizontal USD faces and triangulate every concave polygon correctly."""
    axis_indices = [index for index in range(3) if index != up_index]
    kept: list[np.ndarray] = []
    indices = list(face_indices)
    cursor = 0
    for face_number, count in enumerate(face_counts):
        face = indices[cursor : cursor + count]
        cursor += count
        if count < 3:
            continue
        if len(face) != count or min(face) < 0 or max(face) >= len(points):
            raise RuntimeError(f"Invalid face indices in {mesh_label}, face {face_number}.")
        polygon_3d = points[face]
        normal = polygon_normal(polygon_3d)
        normal_length = float(np.linalg.norm(normal))
        if normal_length <= EPSILON:
            continue
        if abs(normal[up_index]) / normal_length < 0.80:
            continue
        polygon_2d = polygon_3d[:, axis_indices]
        if abs(polygon_signed_area(polygon_2d)) <= EPSILON:
            continue
        kept.extend(triangulate_polygon(polygon_2d, f"{mesh_label}, face {face_number}"))
    if not kept:
        return np.empty((0, 3, 2), dtype=float)
    return np.asarray(kept, dtype=float)


def load_with_pxr(usd_path: Path, mesh_path: str | None) -> FloorTriangles:
    configure_openusd_dlls()
    from pxr import Gf, Usd, UsdGeom  # type: ignore

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise RuntimeError(f"OpenUSD could not open: {usd_path}")

    up_axis = str(UsdGeom.GetStageUpAxis(stage) or UsdGeom.Tokens.y).upper()
    if up_axis not in {"Y", "Z"}:
        raise RuntimeError(f"Only Y-up and Z-up USD stages are supported, not {up_axis}-up.")
    up_index = 1 if up_axis == "Y" else 2
    horizontal_axes = ("X", "Z") if up_axis == "Y" else ("X", "Y")
    xform_cache = UsdGeom.XformCache()
    meshes: list[tuple[str, np.ndarray]] = []

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if mesh_path and str(prim.GetPath()) != mesh_path:
            continue
        mesh = UsdGeom.Mesh(prim)
        raw_points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not raw_points or not counts or not indices:
            continue

        matrix = xform_cache.GetLocalToWorldTransform(prim)
        world_points = np.asarray(
            [[float(matrix.Transform(Gf.Vec3d(point))[i]) for i in range(3)] for point in raw_points],
            dtype=float,
        )
        projected = project_horizontal_faces(world_points, counts, indices, up_index, str(prim.GetPath()))
        if len(projected):
            meshes.append((str(prim.GetPath()), projected))

    if mesh_path and not meshes:
        raise RuntimeError(f"Mesh {mesh_path} was not found or has no horizontal faces.")
    return choose_floor_mesh(meshes, up_axis, horizontal_axes)


def _extract_bracket_value(mesh_text: str, name: str) -> str | None:
    """Return the bracketed USDA array assigned to one mesh property."""
    marker = mesh_text.find(name)
    if marker < 0:
        return None
    start = mesh_text.find("[", marker)
    if start < 0:
        return None
    depth = 0
    for index in range(start, len(mesh_text)):
        char = mesh_text[index]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return mesh_text[start + 1 : index]
    return None


def _mesh_blocks(usda_text: str) -> Iterable[tuple[str, str]]:
    """Yield simple def Mesh blocks from a USDA file without external parsers."""
    import re

    pattern = re.compile(r'\bdef\s+Mesh\s+"([^"]+)"[^\{]*\{')
    for match in pattern.finditer(usda_text):
        depth = 1
        index = match.end()
        while index < len(usda_text) and depth:
            if usda_text[index] == "{":
                depth += 1
            elif usda_text[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            yield match.group(1), usda_text[match.end() : index - 1]


def load_with_usdcat(usd_path: Path, mesh_path: str | None, usdcat: str | None) -> FloorTriangles:
    """Fallback for a machine that has usdcat.exe but no compatible pxr Python."""
    import re

    executable = usdcat or os.environ.get("USDCAT")
    if not executable:
        executable = shutil.which("usdcat")
    if not executable:
        raise RuntimeError(
            "Cannot import pxr and usdcat.exe was not found. Install dependencies with "
            "pip install -r requirements.txt, or pass --usdcat <path-to-usdcat.exe>."
        )

    with tempfile.TemporaryDirectory(prefix="usd_path_") as temp_dir:
        usda_path = Path(temp_dir) / "floor.usda"
        command = [executable, "--out", str(usda_path), str(usd_path)]
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        if result.returncode or not usda_path.is_file():
            detail = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"usdcat conversion failed: {detail or result.returncode}")
        text = usda_path.read_text(encoding="utf-8")

    up_match = re.search(r'upAxis\s*=\s*"([YZ])"', text, flags=re.IGNORECASE)
    up_axis = up_match.group(1).upper() if up_match else "Y"
    up_index = 1 if up_axis == "Y" else 2
    horizontal_axes = ("X", "Z") if up_axis == "Y" else ("X", "Y")
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    meshes: list[tuple[str, np.ndarray]] = []

    for name, block in _mesh_blocks(text):
        if mesh_path and name != mesh_path.rsplit("/", 1)[-1]:
            continue
        point_text = _extract_bracket_value(block, "points")
        count_text = _extract_bracket_value(block, "faceVertexCounts")
        index_text = _extract_bracket_value(block, "faceVertexIndices")
        if not point_text or not count_text or not index_text:
            continue
        tuples = re.findall(r"\(([^)]*)\)", point_text)
        points = np.asarray(
            [[float(value) for value in re.findall(number, item)[:3]] for item in tuples], dtype=float
        )
        counts = [int(value) for value in re.findall(r"-?\d+", count_text)]
        indices = [int(value) for value in re.findall(r"-?\d+", index_text)]
        if len(points) and counts and indices:
            projected = project_horizontal_faces(points, counts, indices, up_index, name)
            if len(projected):
                meshes.append((name, projected))

    return choose_floor_mesh(meshes, up_axis, horizontal_axes)


def choose_floor_mesh(
    meshes: list[tuple[str, np.ndarray]], up_axis: str, horizontal_axes: tuple[str, str]
) -> FloorTriangles:
    if not meshes:
        raise RuntimeError(
            "No horizontal Mesh faces were found. Export the walkable floor as a Mesh, "
            "or use --mesh-path to select the correct floor mesh."
        )
    areas = [float(np.abs([signed_area(triangle) for triangle in triangles]).sum()) for _, triangles in meshes]
    largest = int(np.argmax(areas))
    name, triangles = meshes[largest]
    return FloorTriangles(triangles=triangles, up_axis=up_axis, horizontal_axes=horizontal_axes, source_meshes=[name])


def load_floor(usd_path: Path, mesh_path: str | None, usdcat: str | None) -> FloorTriangles:
    try:
        return load_with_pxr(usd_path, mesh_path)
    except ImportError as error:
        print(f"Note: pxr is unavailable ({error}). Falling back to usdcat.")
    except OSError as error:
        print(f"Note: pxr could not load ({error}). Falling back to usdcat.")
    return load_with_usdcat(usd_path, mesh_path, usdcat)


def signed_area(triangle: np.ndarray) -> float:
    return float(
        (triangle[1, 0] - triangle[0, 0]) * (triangle[2, 1] - triangle[0, 1])
        - (triangle[1, 1] - triangle[0, 1]) * (triangle[2, 0] - triangle[0, 0])
    ) / 2.0


def rasterize(triangles: np.ndarray, resolution: float, padding: float, max_cells: int) -> tuple[np.ndarray, np.ndarray]:
    minimum = triangles.reshape(-1, 2).min(axis=0) - padding
    maximum = triangles.reshape(-1, 2).max(axis=0) + padding
    dimensions = np.ceil((maximum - minimum) / resolution).astype(int)
    width, height = int(dimensions[0]), int(dimensions[1])
    if width <= 0 or height <= 0 or width * height > max_cells:
        raise RuntimeError(
            f"Grid would be {width} x {height} ({width * height:,} cells). Increase --resolution "
            f"or raise --max-cells (current {max_cells:,})."
        )

    walkable = np.zeros((height, width), dtype=bool)
    for triangle in triangles:
        low = triangle.min(axis=0)
        high = triangle.max(axis=0)
        left = max(0, int(math.floor((low[0] - minimum[0]) / resolution)))
        right = min(width - 1, int(math.floor((high[0] - minimum[0]) / resolution)))
        bottom = max(0, int(math.floor((low[1] - minimum[1]) / resolution)))
        top = min(height - 1, int(math.floor((high[1] - minimum[1]) / resolution)))
        if right < left or top < bottom:
            continue
        columns = minimum[0] + (np.arange(left, right + 1) + 0.5) * resolution
        rows = minimum[1] + (np.arange(bottom, top + 1) + 0.5) * resolution
        xx, yy = np.meshgrid(columns, rows)
        mask = points_in_triangle(xx, yy, triangle)
        walkable[bottom : top + 1, left : right + 1] |= mask
    return walkable, minimum


def points_in_triangle(xx: np.ndarray, yy: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    x1, y1 = triangle[0]
    x2, y2 = triangle[1]
    x3, y3 = triangle[2]
    denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(denominator) <= EPSILON:
        return np.zeros_like(xx, dtype=bool)
    alpha = ((y2 - y3) * (xx - x3) + (x3 - x2) * (yy - y3)) / denominator
    beta = ((y3 - y1) * (xx - x3) + (x1 - x3) * (yy - y3)) / denominator
    gamma = 1.0 - alpha - beta
    return (alpha >= -EPSILON) & (beta >= -EPSILON) & (gamma >= -EPSILON)


def erode_for_circle(walkable: np.ndarray, radius: float, resolution: float) -> np.ndarray:
    """Mark centres where a radius-sized circle stays entirely on the floor."""
    # Cells represent areas, not mathematical points. Include half a cell diagonal
    # so a circle accepted by the grid cannot visually leak across an edge.
    conservative_radius = radius + resolution * math.sqrt(2) / 2.0
    radius_cells = int(math.ceil(conservative_radius / resolution))
    valid = walkable.copy()
    height, width = walkable.shape
    padded = np.pad(walkable, radius_cells, mode="constant", constant_values=False)
    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            if math.hypot(dx * resolution, dy * resolution) > conservative_radius + EPSILON:
                continue
            y0 = radius_cells + dy
            x0 = radius_cells + dx
            valid &= padded[y0 : y0 + height, x0 : x0 + width]
    return valid


def world_to_cell(point: tuple[float, float], origin: np.ndarray, resolution: float, shape: tuple[int, int]) -> tuple[int, int]:
    column = int(math.floor((point[0] - origin[0]) / resolution))
    row = int(math.floor((point[1] - origin[1]) / resolution))
    height, width = shape
    if not (0 <= row < height and 0 <= column < width):
        raise RuntimeError(f"Point {point} is outside the floor map.")
    return row, column


def cell_to_world(cell: tuple[int, int], origin: np.ndarray, resolution: float) -> tuple[float, float]:
    row, column = cell
    return (float(origin[0] + (column + 0.5) * resolution), float(origin[1] + (row + 0.5) * resolution))


def nearest_valid(valid: np.ndarray, cell: tuple[int, int], max_distance: float, resolution: float) -> tuple[int, int]:
    if valid[cell]:
        return cell
    if max_distance <= 0:
        raise RuntimeError(
            f"Point maps to blocked cell {cell}. Move it away from a hole/edge, reduce --radius, "
            "or use --snap-distance to allow a nearby valid centre."
        )
    radius = int(math.ceil(max_distance / resolution))
    row, column = cell
    for distance in range(1, radius + 1):
        for dy in range(-distance, distance + 1):
            for dx in range(-distance, distance + 1):
                if max(abs(dx), abs(dy)) != distance or math.hypot(dx, dy) * resolution > max_distance:
                    continue
                candidate = (row + dy, column + dx)
                if 0 <= candidate[0] < valid.shape[0] and 0 <= candidate[1] < valid.shape[1] and valid[candidate]:
                    return candidate
    raise RuntimeError(f"No valid centre exists within {max_distance} units of point cell {cell}.")


MOVES = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
    (0, 0),
]


def move_is_walkable(valid: np.ndarray, current: Cell, candidate: Cell) -> bool:
    """Check a grid move and prevent diagonal corner cutting."""
    height, width = valid.shape
    row, column = candidate
    if not (0 <= row < height and 0 <= column < width and valid[candidate]):
        return False
    dy = candidate[0] - current[0]
    dx = candidate[1] - current[1]
    if abs(dy) == 1 and abs(dx) == 1:
        return bool(valid[current[0] + dy, current[1]] and valid[current[0], current[1] + dx])
    return True


def grid_distance_map(valid: np.ndarray, goal: Cell) -> np.ndarray:
    """Compute exact static step distances to a goal and mark disconnected cells."""
    distances = np.full(valid.shape, -1, dtype=np.int32)
    distances[goal] = 0
    queue: deque[Cell] = deque([goal])
    while queue:
        current = queue.popleft()
        for dy, dx in MOVES[:-1]:
            candidate = (current[0] + dy, current[1] + dx)
            if not (0 <= candidate[0] < valid.shape[0] and 0 <= candidate[1] < valid.shape[1]):
                continue
            if distances[candidate] >= 0:
                continue
            if not move_is_walkable(valid, current, candidate):
                continue
            distances[candidate] = distances[current] + 1
            queue.append(candidate)
    return distances


def goal_is_safe_after(goal: Cell, time_step: int, constraints: frozenset[MotionConstraint]) -> bool:
    """An arrived person remains at the goal, so future goal waits must be allowed."""
    return not any(
        constrained_time >= time_step and start == goal and end == goal
        for constrained_time, start, end in constraints
    )


def space_time_astar(
    valid: np.ndarray,
    start: Cell,
    goal: Cell,
    constraints: frozenset[MotionConstraint],
    static_distances: np.ndarray | None = None,
) -> list[Cell]:
    """Find the minimum-arrival-time path for one person under CBS constraints."""
    if static_distances is None:
        static_distances = grid_distance_map(valid, goal)
    if static_distances[start] < 0:
        raise RuntimeError("No static route connects this person's start and goal.")
    start_state = (start, 0)
    sequence = 0
    start_geometric_estimate = math.hypot(goal[0] - start[0], goal[1] - start[1])
    queue: list[tuple[int, float, int, int, Cell]] = [
        (int(static_distances[start]), start_geometric_estimate, 0, sequence, start)
    ]
    previous: dict[tuple[Cell, int], tuple[Cell, int]] = {}
    geometric_costs: dict[tuple[Cell, int], float] = {start_state: 0.0}
    closed: set[tuple[Cell, int]] = set()

    while queue:
        _, _, time_step, _, current = heapq.heappop(queue)
        state = (current, time_step)
        if state in closed:
            continue
        closed.add(state)
        if current == goal and goal_is_safe_after(goal, time_step, constraints):
            states = [state]
            while states[-1] != start_state:
                states.append(previous[states[-1]])
            return [cell for cell, _ in reversed(states)]

        next_time = time_step + 1
        for dy, dx in MOVES:
            candidate = (current[0] + dy, current[1] + dx)
            if not move_is_walkable(valid, current, candidate):
                continue
            if static_distances[candidate] < 0:
                continue
            if (time_step, current, candidate) in constraints:
                continue
            next_state = (candidate, next_time)
            next_geometric_cost = geometric_costs[state] + math.hypot(dx, dy)
            if next_state in closed or next_geometric_cost + EPSILON >= geometric_costs.get(next_state, math.inf):
                continue
            previous[next_state] = state
            geometric_costs[next_state] = next_geometric_cost
            sequence += 1
            step_estimate = next_time + int(static_distances[candidate])
            geometric_estimate = next_geometric_cost + math.hypot(goal[0] - candidate[0], goal[1] - candidate[1])
            heapq.heappush(queue, (step_estimate, geometric_estimate, next_time, sequence, candidate))

    raise RuntimeError("No route exists for this radius and the current time constraints.")


def minimum_swept_point_distance(
    first_from: Point,
    first_to: Point,
    second_from: Point,
    second_to: Point,
) -> float:
    """Minimum distance between two synchronized continuous line motions."""
    relative_start = np.asarray(first_from, dtype=float) - np.asarray(second_from, dtype=float)
    relative_velocity = (
        np.asarray(first_to, dtype=float)
        - np.asarray(first_from, dtype=float)
        - np.asarray(second_to, dtype=float)
        + np.asarray(second_from, dtype=float)
    )
    speed_squared = float(np.dot(relative_velocity, relative_velocity))
    if speed_squared <= EPSILON:
        closest_time = 0.0
    else:
        closest_time = min(1.0, max(0.0, -float(np.dot(relative_start, relative_velocity)) / speed_squared))
    return float(np.linalg.norm(relative_start + closest_time * relative_velocity))


def trajectory_length(path: tuple[Point, ...] | list[Point]) -> float:
    return sum(math.dist(first, second) for first, second in zip(path, path[1:]))


def segment_is_clear(
    valid: np.ndarray,
    first: Point,
    second: Point,
    origin: np.ndarray,
    resolution: float,
) -> bool:
    """Conservatively verify that an any-angle centre segment stays in valid cells."""
    samples = max(1, int(math.ceil(math.dist(first, second) / (resolution * 0.2))))
    for sample in range(samples + 1):
        ratio = sample / samples
        point = (
            first[0] + (second[0] - first[0]) * ratio,
            first[1] + (second[1] - first[1]) * ratio,
        )
        try:
            cell = world_to_cell(point, origin, resolution, valid.shape)
        except RuntimeError:
            return False
        if not valid[cell]:
            return False
    return True
