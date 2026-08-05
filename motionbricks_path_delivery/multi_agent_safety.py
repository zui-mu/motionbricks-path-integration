"""Validate multi-agent MotionBricks root trajectories against planner radii.

This module stays outside NVIDIA MotionBricks. It reads generated NPZ files,
compares the actual world-space root paths against the disc radii used by the
planner, and reports which agents need stricter tracking.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from navigation_safety import StaticSafetyMap


def _load_paths(paths_json: Path) -> tuple[dict[str, dict[str, Any]], float, float, StaticSafetyMap | None]:
    with paths_json.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)
    agents = document.get("agents") if isinstance(document, dict) else None
    if not isinstance(agents, list) or not agents:
        raise ValueError("paths JSON must contain a non-empty agents array")
    radii: dict[str, dict[str, Any]] = {}
    for index, agent in enumerate(agents):
        agent_id = str(agent.get("id", index))
        radii[agent_id] = {
            "radius": float(agent.get("planning_radius", agent.get("radius", 0.25))),
            "speed": float(agent.get("speed", agent.get("max_speed", 1.0))),
            "planned_positions": np.asarray(
                [
                    record["position"]
                    for record in agent.get("trajectory", [])
                    if isinstance(record, dict) and "position" in record
                ],
                dtype=np.float64,
            ).reshape(-1, 2),
        }
    return (
        radii,
        float(document.get("person_clearance", 0.0)),
        float(document.get("clearance", 0.0)),
        StaticSafetyMap.from_paths_document(document),
    )


def _load_npz_roots(output_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(output_dir.glob("motionbricks_*_full.npz")):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            agent_id = str(metadata.get("agent_id", path.stem))
            qpos_key = "qpos_world" if "qpos_world" in data else "qpos"
            qpos = data[qpos_key].astype(np.float32)
            times = data["times"].astype(np.float32) if "times" in data else np.arange(len(qpos), dtype=np.float32) / 30.0
            records[agent_id] = {
                "path": str(path),
                "times": times,
                "root_xy": qpos[:, :2].copy(),
                "root_lock_to_planned_path": bool(metadata.get("root_lock_to_planned_path", False)),
            }
    if not records:
        raise FileNotFoundError(f"No motionbricks_*_full.npz files found in {output_dir}")
    return records


def _position_at(record: dict[str, Any], time_seconds: float) -> np.ndarray:
    times = np.asarray(record["times"], dtype=np.float32)
    roots = np.asarray(record["root_xy"], dtype=np.float32)
    query = float(np.clip(time_seconds, float(times[0]), float(times[-1])))
    return np.asarray(
        [
            np.interp(query, times, roots[:, 0]),
            np.interp(query, times, roots[:, 1]),
        ],
        dtype=np.float32,
    )


def analyze_multi_agent_safety(
    paths_json: Path,
    output_dir: Path,
    *,
    safety_extra_clearance: float = 0.0,
    minimum_body_radius: float = 0.25,
) -> dict[str, Any]:
    specs, person_clearance, static_clearance, static_map = _load_paths(paths_json)
    records = _load_npz_roots(output_dir)
    missing = sorted(set(specs).difference(records))
    if missing:
        raise FileNotFoundError("Missing MotionBricks NPZ files for agents: " + ", ".join(missing))

    all_times = sorted(
        {
            float(time_value)
            for agent_id in specs
            for time_value in np.asarray(records[agent_id]["times"], dtype=np.float32)
        }
    )
    pairs: list[dict[str, Any]] = []
    risky_agents: set[str] = set()
    minimum_clearance_margin = float("inf")
    static_results: list[dict[str, Any]] = []
    static_risky_agents: set[str] = set()
    minimum_static_margin = float("inf")
    if static_map is not None:
        for agent_id in specs:
            hard_required = (
                max(specs[agent_id]["radius"], float(minimum_body_radius))
                + float(safety_extra_clearance)
            )
            preferred_required = hard_required + static_clearance
            clearances = np.asarray(
                [static_map.clearance_at(position) for position in records[agent_id]["root_xy"]],
                dtype=np.float64,
            )
            planned_positions = np.asarray(specs[agent_id]["planned_positions"], dtype=np.float64).reshape(-1, 2)
            planned_clearances = np.asarray(
                [static_map.clearance_at(position) for position in planned_positions],
                dtype=np.float64,
            )
            frame_index = int(np.argmin(clearances))
            minimum = float(clearances[frame_index])
            margin = minimum - hard_required
            planned_minimum = (
                float(np.min(planned_clearances))
                if len(planned_clearances)
                else None
            )
            planned_margin = (
                planned_minimum - hard_required
                if planned_minimum is not None
                else None
            )
            safe = margin >= -1e-6
            minimum_static_margin = min(minimum_static_margin, margin)
            if not safe:
                static_risky_agents.add(agent_id)
            static_results.append(
                {
                    "agent": agent_id,
                    "minimum_static_clearance": minimum,
                    "required_static_clearance": hard_required,
                    "preferred_static_clearance": preferred_required,
                    "preferred_clearance_margin": minimum - preferred_required,
                    "clearance_margin": margin,
                    "minimum_planned_static_clearance": planned_minimum,
                    "planned_clearance_margin": planned_margin,
                    "generated_tracking_clearance_loss": (
                        planned_minimum - minimum
                        if planned_minimum is not None
                        else None
                    ),
                    "failure_class": (
                        None
                        if safe
                        else (
                            "planned_corridor_insufficient"
                            if planned_margin is not None and planned_margin < -1e-6
                            else "generated_root_left_safe_corridor"
                        )
                    ),
                    "minimum_time_seconds": float(records[agent_id]["times"][frame_index]),
                    "collision_free": bool(safe),
                }
            )

    agent_ids = list(specs)
    for first_index in range(len(agent_ids)):
        for second_index in range(first_index + 1, len(agent_ids)):
            first = agent_ids[first_index]
            second = agent_ids[second_index]
            required = (
                specs[first]["radius"]
                + specs[second]["radius"]
                + person_clearance
                + float(safety_extra_clearance)
            )
            minimum_distance = float("inf")
            minimum_time = 0.0
            for time_seconds in all_times:
                distance = float(
                    np.linalg.norm(
                        _position_at(records[first], time_seconds)
                        - _position_at(records[second], time_seconds)
                    )
                )
                if distance < minimum_distance:
                    minimum_distance = distance
                    minimum_time = time_seconds
            margin = minimum_distance - required
            minimum_clearance_margin = min(minimum_clearance_margin, margin)
            safe = margin >= -1e-6
            if not safe:
                risky_agents.update((first, second))
            pairs.append(
                {
                    "agents": [first, second],
                    "minimum_root_distance": minimum_distance,
                    "required_root_distance": required,
                    "clearance_margin": margin,
                    "minimum_time_seconds": minimum_time,
                    "collision_free": bool(safe),
                }
            )

    if not pairs:
        minimum_clearance_margin = None
    risky_agents.update(static_risky_agents)
    return {
        "paths_json": str(paths_json),
        "output_dir": str(output_dir),
        "agent_count": len(agent_ids),
        "person_clearance": person_clearance,
        "safety_extra_clearance": float(safety_extra_clearance),
        "collision_free": not risky_agents,
        "dynamic_collision_free": not any(not pair["collision_free"] for pair in pairs),
        "static_collision_free": not static_risky_agents,
        "risky_agents": sorted(risky_agents),
        "minimum_clearance_margin": minimum_clearance_margin,
        "minimum_static_clearance_margin": (
            None if static_map is None or not static_results else minimum_static_margin
        ),
        "static_map_available": static_map is not None,
        "static_agents": static_results,
        "pairs": pairs,
        "root_lock_status": {
            agent_id: records[agent_id]["root_lock_to_planned_path"] for agent_id in agent_ids
        },
    }


def save_safety_report(report: dict[str, Any], output_dir: Path, *, suffix: str = "") -> Path:
    name = "multi_agent_safety_report"
    if suffix:
        name += f"_{suffix}"
    path = output_dir / f"{name}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--safety-extra-clearance", type=float, default=0.0)
    args = parser.parse_args()
    report = analyze_multi_agent_safety(
        args.paths.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        safety_extra_clearance=args.safety_extra_clearance,
    )
    path = save_safety_report(report, args.output_dir.expanduser().resolve())
    print(f"safety_report: {path}")
    print(f"collision_free: {report['collision_free']}")
    print(f"risky_agents: {report['risky_agents']}")
    if report["minimum_clearance_margin"] is not None:
        print(f"minimum_clearance_margin: {report['minimum_clearance_margin']:.4f} m")


if __name__ == "__main__":
    main()
