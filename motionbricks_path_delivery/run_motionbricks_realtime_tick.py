"""Run all planner agents in one synchronized game-style MotionBricks loop.

One official model instance is shared, while every planner agent owns an
independent MotionBricks frame buffer and path-controller state. At every
30 FPS simulation tick the runner reads all generated roots, predicts pairwise
conflicts, scales the lower-priority speed command, and then advances each
official context without editing generated poses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from motionbricks_path_adapter import (
    PathTrajectory,
    load_path_trajectory,
    motion_compatible_time_scale,
)
from multi_agent_safety import analyze_multi_agent_safety, save_safety_report
from navigation_safety import NavigationIntent, PredictiveSafetyFilter, StaticSafetyMap
from planner_control_bridge import ClosedLoopPathController
from realtime_tick_supervisor import MultiAgentTickSupervisor, TickSafetyDecision
from run_motionbricks_path_inference import (
    CONTROL_FRAMES,
    FPS,
    _align_initial_agent_heading,
    _convert_output,
    _first_route_direction,
    _load_agent_navigation_profile,
    _load_official_agent,
    _make_control,
)


SUPPORTED_LOCOMOTION_STYLES = {
    "walk",
    "slow_walk",
    "hand_crawling",
    "walk_boxing",
    "elbow_crawling",
    "stealth_walk",
    "injured_walk",
    "walk_stealth",
    "walk_happy_dance",
    "walk_zombie",
    "walk_gun",
    "walk_scared",
    "walk_left",
    "walk_right",
}

@dataclass
class AgentRuntime:
    agent_id: str
    body_radius: float
    planner_clearance: float
    locomotion_style: str
    planner_raw_trajectory: PathTrajectory
    original_trajectory: PathTrajectory
    trajectory: PathTrajectory
    controller: ClosedLoopPathController
    frames: dict
    current_frame_idx: int
    previous_input: dict | None
    qpos: list[np.ndarray] = field(default_factory=list)
    desired_positions: list[np.ndarray] = field(default_factory=list)
    target_positions: list[np.ndarray] = field(default_factory=list)
    desired_speeds: list[float] = field(default_factory=list)
    control_states: list[str] = field(default_factory=list)
    progress_times: list[float] = field(default_factory=list)
    speed_scales: list[float] = field(default_factory=list)
    motion_states: list[str] = field(default_factory=list)
    safety_reasons: list[str] = field(default_factory=list)
    yielding_to: list[str] = field(default_factory=list)
    dynamic_clearances: list[float] = field(default_factory=list)
    dynamic_heading_offsets: list[float] = field(default_factory=list)
    planner_raw_speeds: list[float] = field(default_factory=list)
    requested_speeds: list[float] = field(default_factory=list)
    committed_speeds: list[float] = field(default_factory=list)
    generation_boundaries: list[bool] = field(default_factory=list)
    goal_distances: list[float] = field(default_factory=list)
    measured_root_speeds: list[float] = field(default_factory=list)
    terminal_predicted_stop_distances: list[float] = field(default_factory=list)
    terminal_remaining_distances: list[float] = field(default_factory=list)
    terminal_lateral_errors: list[float] = field(default_factory=list)
    generated_chunks: int = 0
    arrived: bool = False
    last_committed_control: dict | None = None
    last_committed_speed: float = 0.0
    previous_state: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--path-scale", type=float, default=1.0)
    parser.add_argument("--motion-time-scale", type=float, default=1.0)
    parser.add_argument(
        "--speed-policy",
        choices=["time-scale", "reject"],
        default="time-scale",
        help="Adapt the scene clock or reject input when planner speed exceeds the MotionBricks walk gait.",
    )
    parser.add_argument("--max-walk-speed", type=float, default=1.40)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--post-idle-seconds", type=float, default=3.0)
    parser.add_argument("--max-arrival-extension-seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--controller-dt",
        type=float,
        default=16.0 / 30.0,
        help="MotionBricks regeneration interval; 16/30 matches the official demo default.",
    )
    parser.add_argument(
        "--pass-random-seed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pass a per-update random_seed for reproducibility; disabled matches official WASD input.",
    )
    parser.add_argument("--lookahead-seconds", type=float, default=1.5)
    parser.add_argument("--min-lookahead-meters", type=float, default=0.35)
    parser.add_argument("--max-lookahead-meters", type=float, default=1.50)
    parser.add_argument("--position-gain", type=float, default=0.35)
    parser.add_argument("--max-position-gain", type=float, default=0.75)
    parser.add_argument(
        "--path-direction-mode",
        choices=["static-tangent", "closed-loop"],
        default="closed-loop",
        help="Use only the smoothed static path direction, or add root drift correction.",
    )
    parser.add_argument("--arrival-tolerance-meters", type=float, default=0.20)
    parser.add_argument("--terminal-deceleration-distance-meters", type=float, default=0.90)
    parser.add_argument("--terminal-capture-speed-mps", type=float, default=0.32)
    parser.add_argument("--terminal-min-approach-speed-mps", type=float, default=0.18)
    parser.add_argument("--terminal-max-settle-seconds", type=float, default=1.20)
    parser.add_argument("--terminal-idle-base-distance-meters", type=float, default=0.10)
    parser.add_argument("--terminal-idle-speed-seconds", type=float, default=0.45)
    parser.add_argument("--terminal-max-cross-track-meters", type=float, default=0.35)
    parser.add_argument("--terminal-monitor-distance-meters", type=float, default=1.50)
    parser.add_argument("--terminal-slow-speed-mps", type=float, default=0.55)
    parser.add_argument("--terminal-release-tolerance-meters", type=float, default=0.05)
    parser.add_argument("--terminal-min-heading-alignment", type=float, default=0.35)
    parser.add_argument("--route-recovery-distance-meters", type=float, default=0.75)
    parser.add_argument("--control-position-smoothing-seconds", type=float, default=0.75)
    parser.add_argument("--control-speed-smoothing-seconds", type=float, default=0.80)
    parser.add_argument("--turn-slowdown-degrees", type=float, default=18.0)
    parser.add_argument("--turn-slowdown-min-factor", type=float, default=0.65)
    parser.add_argument(
        "--use-curvature-constraints",
        action="store_true",
        help="Opt in to point-like keypoint guidance; smooth realtime mode leaves it disabled.",
    )
    parser.add_argument("--g1-minimum-radius-meters", type=float, default=0.25)
    parser.add_argument("--static-safety-extra-clearance-meters", type=float, default=0.0)
    parser.add_argument("--static-safety-horizon-seconds", type=float, default=0.90)
    parser.add_argument("--static-safety-response-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-extra-clearance-meters", type=float, default=0.08)
    parser.add_argument("--dynamic-horizon-seconds", type=float, default=1.8)
    parser.add_argument("--dynamic-response-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-acceleration-per-second", type=float, default=0.70)
    parser.add_argument("--dynamic-deceleration-per-second", type=float, default=1.80)
    parser.add_argument("--dynamic-release-ticks", type=int, default=4)
    parser.add_argument("--dynamic-minimum-moving-speed", type=float, default=0.32)
    parser.add_argument(
        "--dynamic-light-turn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When yielding would require WAIT, allow a stable small dynamic avoidance turn.",
    )
    parser.add_argument(
        "--dynamic-light-turn-angles-degrees",
        type=float,
        nargs="+",
        default=[2.0, -2.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0, 10.0, -10.0, 12.0, -12.0, 15.0, -15.0, 18.0, -18.0],
        help="Small heading offsets evaluated only after speed-only yielding cannot avoid WAIT.",
    )
    parser.add_argument("--dynamic-light-turn-extra-clearance-meters", type=float, default=0.04)
    parser.add_argument("--dynamic-light-turn-hard-extra-clearance-meters", type=float, default=0.01)
    parser.add_argument("--dynamic-light-turn-trend-window-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-light-turn-min-trend-gain-meters", type=float, default=0.015)
    parser.add_argument("--dynamic-light-turn-max-lateral-deviation-meters", type=float, default=0.45)
    parser.add_argument("--dynamic-light-turn-hold-ticks", type=int, default=8)
    parser.add_argument("--dynamic-stationary-obstacle-horizon-seconds", type=float, default=2.8)
    parser.add_argument("--minimum-gait-speed-mps", type=float, default=0.45)
    parser.add_argument("--startup-ramp-seconds", type=float, default=0.45)
    parser.add_argument("--startup-min-speed-factor", type=float, default=0.25)
    parser.add_argument("--tempo-match-gain", type=float, default=1.0)
    parser.add_argument("--slow-walk-threshold", type=float, default=0.42)
    parser.add_argument("--idle-speed-threshold", type=float, default=0.05)
    parser.add_argument("--specific-target-mode", choices=["point", "trajectory"], default="trajectory")
    parser.add_argument("--specific-target-future-seconds", type=float, default=1.0)
    parser.add_argument("--specific-target-schedule-blend", type=float, default=0.35)
    parser.add_argument(
        "--no-specific-target",
        action="store_true",
        help="Deprecated compatibility flag; precise targets are already disabled by default.",
    )
    parser.add_argument(
        "--use-specific-target",
        action="store_true",
        help="Opt in to the experimental precise future target window.",
    )
    parser.add_argument("--fail-on-unsafe", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _control_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        post_idle_seconds=float(args.post_idle_seconds),
        lookahead_seconds=float(args.lookahead_seconds),
        path_scale=float(args.path_scale),
        position_gain=float(args.position_gain),
        startup_ramp_seconds=float(args.startup_ramp_seconds),
        startup_min_speed_factor=float(args.startup_min_speed_factor),
        tempo_match_gain=float(args.tempo_match_gain),
        terminal_idle_strategy="official_idle_postprocess",
        idle_speed_threshold=float(args.idle_speed_threshold),
        slow_walk_threshold=float(args.slow_walk_threshold),
        minimum_gait_speed_mps=float(args.minimum_gait_speed_mps),
        seed=int(args.seed),
        omit_target_vel=True,
        omit_random_seed=not bool(args.pass_random_seed),
        no_specific_target=bool(args.no_specific_target) or not bool(args.use_specific_target),
        specific_target_future_seconds=float(args.specific_target_future_seconds),
        specific_target_schedule_blend=float(args.specific_target_schedule_blend),
        specific_target_mode=str(args.specific_target_mode),
    )


def _activate(shared_agent, runtime: AgentRuntime) -> None:
    shared_agent.frames = runtime.frames
    shared_agent._current_frame_idx = int(runtime.current_frame_idx)
    if runtime.previous_input is None:
        if hasattr(shared_agent, "_prev_input"):
            delattr(shared_agent, "_prev_input")
    else:
        shared_agent._prev_input = runtime.previous_input


def _deactivate(shared_agent, runtime: AgentRuntime) -> None:
    runtime.frames = shared_agent.frames
    runtime.current_frame_idx = int(shared_agent._current_frame_idx)
    runtime.previous_input = getattr(shared_agent, "_prev_input", None)


def _measured_velocity(runtime: AgentRuntime) -> np.ndarray:
    window = min(3, len(runtime.qpos) - 1)
    if window <= 0:
        return np.zeros(2, dtype=np.float32)
    return (
        (runtime.qpos[-1][:2] - runtime.qpos[-1 - window][:2])
        * (FPS / float(window))
    ).astype(np.float32)


def _create_runtime(
    shared_agent,
    raw_source: PathTrajectory,
    source: PathTrajectory,
    profile_id: str,
    radius: float,
    clearance: float,
    locomotion_style: str,
    args: argparse.Namespace,
) -> AgentRuntime:
    trajectory = source.make_continuous_control_plan(
        fps=FPS,
        position_smoothing_seconds=float(args.control_position_smoothing_seconds),
        speed_smoothing_seconds=float(args.control_speed_smoothing_seconds),
        turn_slowdown_degrees=float(args.turn_slowdown_degrees),
        turn_slowdown_min_factor=float(args.turn_slowdown_min_factor),
        safety_aware_smoothing=True,
        max_smoothing_deviation_meters=0.14,
        turn_preserve_degrees=18.0,
        turn_preserve_radius_meters=0.85,
    )
    controller = ClosedLoopPathController(
        trajectory,
        path_scale=float(args.path_scale),
        lookahead_seconds=float(args.lookahead_seconds),
        min_lookahead_meters=float(args.min_lookahead_meters),
        max_lookahead_meters=float(args.max_lookahead_meters),
        position_gain=float(args.position_gain),
        max_position_gain=float(args.max_position_gain),
        use_path_correction=str(args.path_direction_mode) == "closed-loop",
        arrival_tolerance_meters=float(args.arrival_tolerance_meters),
        stop_after_seconds=max(float(args.post_idle_seconds), 0.0),
        turn_slowdown_degrees=float(args.turn_slowdown_degrees),
        turn_slowdown_min_factor=float(args.turn_slowdown_min_factor),
        use_curvature_constraints=bool(args.use_curvature_constraints),
        terminal_deceleration_distance_meters=float(args.terminal_deceleration_distance_meters),
        terminal_capture_speed_mps=float(args.terminal_capture_speed_mps),
        terminal_min_approach_speed_mps=float(args.terminal_min_approach_speed_mps),
        terminal_max_settle_seconds=float(args.terminal_max_settle_seconds),
        terminal_idle_base_distance_meters=float(args.terminal_idle_base_distance_meters),
        terminal_idle_speed_seconds=float(args.terminal_idle_speed_seconds),
        terminal_max_cross_track_meters=float(args.terminal_max_cross_track_meters),
        terminal_monitor_distance_meters=float(args.terminal_monitor_distance_meters),
        terminal_slow_speed_mps=float(args.terminal_slow_speed_mps),
        terminal_release_tolerance_meters=float(args.terminal_release_tolerance_meters),
        terminal_min_heading_alignment=float(args.terminal_min_heading_alignment),
        route_recovery_distance_meters=float(args.route_recovery_distance_meters),
    )
    # ``reset`` mutates the current ``frames`` dictionary in place. Allocate a
    # fresh dictionary first so every runtime owns an independent official
    # buffer while the heavy model modules remain shared.
    shared_agent.frames = {
        "model_features": None,
        "mujoco_qpos": None,
        "mode": None,
    }
    shared_agent.reset()
    initial_direction = _first_route_direction(trajectory)
    _align_initial_agent_heading(shared_agent, initial_direction)
    return AgentRuntime(
        agent_id=profile_id,
        body_radius=float(radius),
        planner_clearance=float(clearance),
        locomotion_style=str(locomotion_style),
        planner_raw_trajectory=raw_source,
        original_trajectory=source,
        trajectory=trajectory,
        controller=controller,
        frames=shared_agent.frames,
        current_frame_idx=int(shared_agent._current_frame_idx),
        previous_input=None,
    )


def _load_agent_locomotion_style(paths_file: Path, agent_id: str) -> str:
    with paths_file.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)
    records = document.get("agents") if isinstance(document, dict) else None
    if isinstance(records, list):
        for record in records:
            if str(record.get("id")) == str(agent_id):
                style = str(record.get("locomotion_style", "walk"))
                if style not in SUPPORTED_LOCOMOTION_STYLES:
                    raise ValueError(
                        f"Unsupported locomotion_style for {agent_id}: {style!r}. "
                        f"Supported styles: {sorted(SUPPORTED_LOCOMOTION_STYLES)}"
                    )
                return style
    return "walk"


def _locomotion_style_mode(clip_names: list[str], locomotion_style: str, fallback: str = "walk") -> int:
    if locomotion_style in clip_names:
        return clip_names.index(locomotion_style)
    if fallback in clip_names:
        return clip_names.index(fallback)
    return clip_names.index("walk")


def _apply_tick_decision(control: dict, debug: dict, decision: TickSafetyDecision) -> None:
    scale = float(decision.speed_scale)
    debug["effective_desired_speed"] = float(debug["effective_desired_speed"]) * scale
    for key in (
        "target_vel",
        "specific_target_positions",
        "specific_target_headings",
        "has_specific_target",
    ):
        control.pop(key, None)
    if abs(float(decision.heading_offset_degrees)) > 1e-5:
        angle = math.radians(float(decision.heading_offset_degrees))
        cosine = math.cos(angle)
        sine = math.sin(angle)
        for key in ("movement_direction", "facing_direction"):
            direction = control[key].clone()
            x = direction[:, 0].clone()
            y = direction[:, 1].clone()
            direction[:, 0] = cosine * x - sine * y
            direction[:, 1] = sine * x + cosine * y
            control[key] = direction
    clip_names = list(debug["agent_clip_names"])
    locomotion_style = str(debug.get("locomotion_style", "walk"))
    if str(debug["control_state"]) == "ARRIVE" or decision.motion_state == "WAIT":
        control["mode"] = torch.tensor([clip_names.index("idle")], dtype=torch.int64)
    elif str(debug["control_state"]) == "TERMINAL_SLOW" or decision.motion_state == "SLOW":
        if locomotion_style != "walk" and locomotion_style in clip_names:
            control["mode"] = torch.tensor([clip_names.index(locomotion_style)], dtype=torch.int64)
        elif "slow_walk" in clip_names:
            control["mode"] = torch.tensor([clip_names.index("slow_walk")], dtype=torch.int64)
    else:
        control["mode"] = torch.tensor(
            [_locomotion_style_mode(clip_names, locomotion_style, fallback="walk")],
            dtype=torch.int64,
        )


def _clone_control(control: dict) -> dict:
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in control.items()
    }


def _commit_control_for_generation(
    runtime: AgentRuntime,
    control: dict,
    debug: dict,
    generation_interval_frames: int = CONTROL_FRAMES,
) -> tuple[dict, bool]:
    """Hold one coherent command until the official chunk can regenerate."""

    state = str(debug["control_state"])
    buffer_ready = int(runtime.current_frame_idx) >= max(int(generation_interval_frames), 1)
    entering_terminal = state == "ARRIVE" and runtime.previous_state != "ARRIVE"
    should_commit = runtime.last_committed_control is None or buffer_ready or entering_terminal
    if should_commit:
        runtime.last_committed_control = _clone_control(control)
        runtime.last_committed_speed = float(
            control.get(
                "target_vel",
                torch.tensor([float(debug.get("effective_desired_speed", 0.0))]),
            ).reshape(-1)[0].item()
        )
        runtime.previous_state = state
    return _clone_control(runtime.last_committed_control), bool(should_commit)


def _prepare_terminal_idle_control(control: dict, control_state: str) -> dict:
    """Use official idle without a contradictory future locomotion target."""

    if control_state != "ARRIVE":
        return control
    prepared = _clone_control(control)
    for key in (
        "target_vel",
        "specific_target_positions",
        "specific_target_headings",
        "has_specific_target",
    ):
        prepared.pop(key, None)
    return prepared


def _save_runtime(
    runtime: AgentRuntime,
    shared_agent,
    paths_file: Path,
    output_dir: Path,
    repo: Path,
    checkpoint_paths: dict,
    motionbricks_dir: Path,
    args: argparse.Namespace,
) -> Path:
    qpos_model_raw = np.stack(runtime.qpos).astype(np.float32)
    positions, rotations = _convert_output(shared_agent, qpos_model_raw, args.device)
    qpos = qpos_model_raw.copy()
    origin = runtime.original_trajectory.origin_xy.astype(np.float32) * float(args.path_scale)
    times = np.arange(len(qpos), dtype=np.float32) / float(FPS)
    sampled_times = np.clip(times, 0.0, float(runtime.original_trajectory.duration))
    planned = runtime.original_trajectory.sample(sampled_times, path_scale=float(args.path_scale))
    control_plan = runtime.trajectory.sample(sampled_times, path_scale=float(args.path_scale))
    skeleton = shared_agent._motion_rep.skeleton
    joint_names = np.asarray(skeleton.bone_order_names, dtype="U64")
    joint_parents = skeleton.joint_parents.detach().cpu().numpy().astype(np.int32)
    metadata = {
        "format": "motionbricks-path-animation-v1",
        "generator": "synchronized game-tick adapter using unmodified NVIDIA MotionBricks full inference",
        "runtime_mode": "realtime_tick_supervisor_v1",
        "agent_id": runtime.agent_id,
        "locomotion_style": runtime.locomotion_style,
        "fps": FPS,
        "frames": len(qpos),
        "source_paths_json": str(paths_file),
        "source_usd_file": runtime.original_trajectory.source_usd_file,
        "world_origin_xy": origin.tolist(),
        "repo": str(repo),
        "motionbricks_subproject": str(motionbricks_dir),
        "checkpoints": checkpoint_paths,
        "official_model_chain": ["root", "pose", "VQVAE decoder"],
        "generated_chunks": int(runtime.generated_chunks),
        "root_lock_to_planned_path": False,
        "post_processing": False,
        "terminal_output_lock": False,
        "tick_supervisor_speed_only": not bool(args.dynamic_light_turn),
        "tick_supervisor_heading_edits": bool(args.dynamic_light_turn),
        "dynamic_light_turn_angles_degrees": [float(value) for value in args.dynamic_light_turn_angles_degrees],
        "dynamic_light_turn_max_lateral_deviation_meters": float(args.dynamic_light_turn_max_lateral_deviation_meters),
        "dynamic_stationary_obstacle_horizon_seconds": float(args.dynamic_stationary_obstacle_horizon_seconds),
        "motion_time_scale": float(args.motion_time_scale),
        "effective_motion_time_scale": float(args.effective_motion_time_scale),
        "planner_raw_max_speed_mps": float(args.planner_raw_max_speed_mps),
        "max_walk_speed_mps": float(args.max_walk_speed),
        "speed_policy": str(args.speed_policy),
        "control_style": "official_wasd_like",
        "controller_dt_seconds": float(args.controller_dt),
        "path_direction_mode": str(args.path_direction_mode),
        "pass_random_seed": bool(args.pass_random_seed),
        "terminal_idle_base_distance_meters": float(args.terminal_idle_base_distance_meters),
        "terminal_idle_speed_seconds": float(args.terminal_idle_speed_seconds),
        "terminal_max_cross_track_meters": float(args.terminal_max_cross_track_meters),
        "terminal_monitor_distance_meters": float(args.terminal_monitor_distance_meters),
        "terminal_slow_speed_mps": float(args.terminal_slow_speed_mps),
        "terminal_release_tolerance_meters": float(args.terminal_release_tolerance_meters),
        "terminal_min_heading_alignment": float(args.terminal_min_heading_alignment),
        "route_recovery_distance_meters": float(args.route_recovery_distance_meters),
    }
    safe = "".join(character if character.isalnum() or character in "-_" else "_" for character in runtime.agent_id)
    output = output_dir / f"motionbricks_{safe}_full.npz"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        fps=np.asarray(FPS, dtype=np.int32),
        times=times,
        qpos=qpos,
        qpos_model_raw=qpos_model_raw,
        qpos_world=np.column_stack([qpos[:, 0] + origin[0], qpos[:, 1] + origin[1], qpos[:, 2:]]).astype(np.float32),
        joint_names=joint_names,
        joint_parents=joint_parents,
        joint_positions=positions,
        joint_positions_world=(positions + np.asarray([origin[0], origin[1], 0.0], dtype=np.float32)[None, None, :]).astype(np.float32),
        joint_rotations=rotations,
        planned_positions_xy=planned["positions_xy"],
        planned_positions_world_xy=(planned["positions_xy"] + origin[None, :]).astype(np.float32),
        control_plan_positions_xy=control_plan["positions_xy"],
        control_plan_positions_world_xy=(control_plan["positions_xy"] + origin[None, :]).astype(np.float32),
        control_desired_positions_xy=np.asarray(runtime.desired_positions, dtype=np.float32),
        control_target_positions_xy=np.asarray(runtime.target_positions, dtype=np.float32),
        control_desired_speeds=np.asarray(runtime.desired_speeds, dtype=np.float32),
        control_states=np.asarray(runtime.control_states, dtype="U24"),
        control_motion_states=np.asarray(runtime.motion_states, dtype="U12"),
        control_progress_times=np.asarray(runtime.progress_times, dtype=np.float32),
        control_navigation_speed_scales=np.asarray(runtime.speed_scales, dtype=np.float32),
        control_safety_reasons=np.asarray(runtime.safety_reasons, dtype="U32"),
        control_yielding_to=np.asarray(runtime.yielding_to, dtype="U64"),
        control_dynamic_clearances=np.asarray(runtime.dynamic_clearances, dtype=np.float32),
        control_dynamic_heading_offsets_degrees=np.asarray(runtime.dynamic_heading_offsets, dtype=np.float32),
        control_planner_raw_speeds=np.asarray(runtime.planner_raw_speeds, dtype=np.float32),
        control_motionbricks_requested_speeds=np.asarray(runtime.requested_speeds, dtype=np.float32),
        control_motionbricks_committed_speeds=np.asarray(runtime.committed_speeds, dtype=np.float32),
        control_generation_boundaries=np.asarray(runtime.generation_boundaries, dtype=np.bool_),
        control_goal_distances=np.asarray(runtime.goal_distances, dtype=np.float32),
        control_measured_root_speeds=np.asarray(runtime.measured_root_speeds, dtype=np.float32),
        control_terminal_predicted_stop_distances=np.asarray(runtime.terminal_predicted_stop_distances, dtype=np.float32),
        control_terminal_remaining_distances=np.asarray(runtime.terminal_remaining_distances, dtype=np.float32),
        control_terminal_lateral_errors=np.asarray(runtime.terminal_lateral_errors, dtype=np.float32),
        path_constraint_keypoint_world_xy=(runtime.controller.constraint_positions + origin[None, :]).astype(np.float32),
    )
    return output


def main() -> None:
    args = parse_args()
    if args.controller_dt <= 0:
        raise ValueError("--controller-dt must be positive")
    if args.path_scale <= 0.0:
        raise ValueError("--path-scale must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    paths_file = Path(args.paths).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    repo = Path(args.repo).expanduser().resolve()
    with paths_file.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)
    records = document.get("agents") if isinstance(document, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("paths JSON must contain a non-empty agents array")
    agent_ids = [str(record.get("id", index)) for index, record in enumerate(records)]
    validation = document.get("validation") if isinstance(document, dict) else None
    if isinstance(validation, dict) and validation.get("collision_free") is False:
        print(
            "WARNING: paths.json already reports collision_free=false; "
            "the MotionBricks controller cannot guarantee safety for an invalid planner schedule."
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    load_start = time.perf_counter()
    shared_agent, checkpoint_paths, motionbricks_dir = _load_official_agent(repo, args.device)
    print(f"official models loaded in {time.perf_counter() - load_start:.1f}s")
    raw_sources = {
        agent_id: load_path_trajectory(paths_file, agent_id)
        for agent_id in agent_ids
    }
    effective_scale, raw_max_speed = motion_compatible_time_scale(
        raw_sources.values(),
        requested_scale=float(args.motion_time_scale),
        path_scale=float(args.path_scale),
        max_walk_speed=float(args.max_walk_speed),
        policy=str(args.speed_policy),
    )
    args.effective_motion_time_scale = float(effective_scale)
    args.planner_raw_max_speed_mps = float(raw_max_speed)
    print(
        f"motionbricks_speed_policy: {args.speed_policy}, raw_max={raw_max_speed:.3f}m/s, "
        f"limit={args.max_walk_speed:.3f}m/s, time_scale={effective_scale:.3f}"
    )
    runtimes = {}
    for agent_id in agent_ids:
        profile_id, radius, clearance = _load_agent_navigation_profile(
            paths_file,
            agent_id,
            minimum_radius=float(args.g1_minimum_radius_meters),
        )
        locomotion_style = _load_agent_locomotion_style(paths_file, agent_id)
        runtimes[agent_id] = _create_runtime(
            shared_agent,
            raw_sources[agent_id],
            raw_sources[agent_id].with_time_scale(effective_scale),
            profile_id,
            radius,
            clearance,
            locomotion_style,
            args,
        )
    static_map = StaticSafetyMap.from_paths_json(paths_file)
    static_filters = {
        agent_id: PredictiveSafetyFilter(
            static_map=static_map,
            static_extra_clearance=float(args.static_safety_extra_clearance_meters),
            prediction_horizon_seconds=float(args.static_safety_horizon_seconds),
            response_time_seconds=float(args.static_safety_response_seconds),
        )
        for agent_id in agent_ids
    }
    supervisor = MultiAgentTickSupervisor(
        tick_seconds=1.0 / float(FPS),
        prediction_horizon_seconds=float(args.dynamic_horizon_seconds),
        response_time_seconds=float(args.dynamic_response_seconds),
        extra_clearance_meters=float(args.dynamic_extra_clearance_meters),
        minimum_moving_speed=float(args.dynamic_minimum_moving_speed),
        acceleration_per_second=float(args.dynamic_acceleration_per_second),
        deceleration_per_second=float(args.dynamic_deceleration_per_second),
        release_ticks=int(args.dynamic_release_ticks),
        static_map=static_map,
        static_extra_clearance_meters=float(args.static_safety_extra_clearance_meters),
        light_turn_enabled=bool(args.dynamic_light_turn),
        light_turn_angles_degrees=args.dynamic_light_turn_angles_degrees,
        light_turn_extra_clearance_meters=float(args.dynamic_light_turn_extra_clearance_meters),
        light_turn_hard_extra_clearance_meters=float(args.dynamic_light_turn_hard_extra_clearance_meters),
        light_turn_trend_window_seconds=float(args.dynamic_light_turn_trend_window_seconds),
        light_turn_min_trend_gain_meters=float(args.dynamic_light_turn_min_trend_gain_meters),
        light_turn_max_lateral_deviation_meters=float(args.dynamic_light_turn_max_lateral_deviation_meters),
        light_turn_hold_ticks=int(args.dynamic_light_turn_hold_ticks),
        stationary_obstacle_horizon_seconds=float(args.dynamic_stationary_obstacle_horizon_seconds),
    )
    maximum_route_end = max(runtime.trajectory.arrival_time for runtime in runtimes.values())
    end_time = maximum_route_end + float(args.post_idle_seconds) + float(args.max_arrival_extension_seconds)
    if args.max_seconds is not None:
        end_time = min(end_time, max(float(args.max_seconds), 1.0 / FPS))
    sample_times = np.arange(int(math.floor(end_time * FPS)) + 1, dtype=np.float32) / float(FPS)
    control_args = _control_args(args)
    generation_interval_frames = max(1, int(round(float(args.controller_dt) * FPS)))
    print(f"realtime_tick_agents: {agent_ids}")
    print(f"realtime_tick_frames: {len(sample_times)}")
    print(
        "realtime_tick_control: official_wasd_like, "
        f"controller_dt={args.controller_dt:.3f}s, "
        f"path_direction={args.path_direction_mode}"
    )
    print("realtime_tick_model_sharing: one official model, independent frame buffers")
    inference_start = time.perf_counter()
    all_arrived_time: float | None = None

    for frame_index, sim_time_value in enumerate(sample_times):
        sim_time = float(sim_time_value)
        qpos_by_agent: dict[str, np.ndarray] = {}
        velocity_by_agent: dict[str, np.ndarray] = {}
        nominal: dict[str, tuple[dict, dict]] = {}
        intents: dict[str, NavigationIntent] = {}

        for agent_id in agent_ids:
            runtime = runtimes[agent_id]
            _activate(shared_agent, runtime)
            qpos = np.asarray(shared_agent.get_next_frame(), dtype=np.float32)
            runtime.qpos.append(qpos.copy())
            qpos_by_agent[agent_id] = qpos
            velocity = _measured_velocity(runtime)
            velocity_by_agent[agent_id] = velocity
            _deactivate(shared_agent, runtime)

        for agent_id in agent_ids:
            runtime = runtimes[agent_id]
            _activate(shared_agent, runtime)
            control, debug = _make_control(
                shared_agent,
                runtime.trajectory,
                None,
                runtime.controller,
                sim_time,
                qpos_by_agent[agent_id],
                velocity_by_agent[agent_id],
                control_args,
                args.device,
                static_filters[agent_id],
                agent_id,
                runtime.body_radius,
                1.0,
                command_latency_seconds=max(
                    0.0,
                    (generation_interval_frames - int(runtime.current_frame_idx))
                    / float(FPS),
                ),
            )
            debug["actual_position"] = qpos_by_agent[agent_id][:2].copy()
            nominal[agent_id] = (control, debug)
            world_origin = runtime.original_trajectory.origin_xy.astype(np.float32) * float(args.path_scale)
            intents[agent_id] = NavigationIntent(
                agent_id=agent_id,
                position_xy=(qpos_by_agent[agent_id][:2] + world_origin).astype(np.float32),
                velocity_xy=velocity_by_agent[agent_id].astype(np.float32),
                movement_direction=np.asarray(debug["movement_direction"], dtype=np.float32),
                facing_direction=np.asarray(debug["facing_direction"], dtype=np.float32),
                target_position=(np.asarray(debug["target_position"], dtype=np.float32) + world_origin),
                target_speed=float(debug["effective_desired_speed"]),
                body_radius=float(runtime.body_radius),
                is_stationary_obstacle=bool(runtime.arrived or str(debug["control_state"]) == "ARRIVE"),
                locomotion_style=runtime.locomotion_style,
            )
            _deactivate(shared_agent, runtime)

        decisions = supervisor.step(intents, priority_order=agent_ids)
        for agent_id in agent_ids:
            runtime = runtimes[agent_id]
            control, debug = nominal[agent_id]
            decision = decisions[agent_id]
            debug["agent_clip_names"] = list(shared_agent._clip_holder.CLIPS.keys())
            debug["locomotion_style"] = runtime.locomotion_style
            _apply_tick_decision(control, debug, decision)
            _activate(shared_agent, runtime)
            requested_speed = float(
                control.get(
                    "target_vel",
                    torch.tensor([float(debug["effective_desired_speed"])]),
                ).reshape(-1)[0].item()
            )
            control = _prepare_terminal_idle_control(control, str(debug["control_state"]))
            control, generation_boundary = _commit_control_for_generation(
                runtime,
                control,
                debug,
                generation_interval_frames=generation_interval_frames,
            )
            features_before = shared_agent.frames["model_features"]
            with torch.no_grad():
                shared_agent.generate_new_frames(
                    control,
                    controller_dt=float(args.controller_dt),
                )
            generated_now = shared_agent.frames["model_features"] is not features_before
            if generated_now:
                runtime.generated_chunks += 1
            _deactivate(shared_agent, runtime)
            runtime.desired_positions.append(np.asarray(debug["desired_position"], dtype=np.float32))
            runtime.target_positions.append(np.asarray(debug["target_position"], dtype=np.float32))
            runtime.desired_speeds.append(float(debug["effective_desired_speed"]))
            runtime.control_states.append(str(debug["control_state"]))
            runtime.progress_times.append(float(debug["segment_end_time"]))
            runtime.arrived = bool(debug["arrived"])
            runtime.speed_scales.append(float(decision.speed_scale))
            runtime.motion_states.append(str(decision.motion_state))
            runtime.safety_reasons.append(decision.reason)
            runtime.yielding_to.append(decision.yielding_to or "")
            runtime.dynamic_clearances.append(
                float("nan")
                if decision.predicted_clearance_meters is None
                else float(decision.predicted_clearance_meters)
            )
            runtime.dynamic_heading_offsets.append(float(decision.heading_offset_degrees))
            raw_time = min(
                sim_time / float(args.effective_motion_time_scale),
                runtime.planner_raw_trajectory.arrival_time,
            )
            raw_sample = runtime.planner_raw_trajectory.sample(
                [raw_time],
                path_scale=float(args.path_scale),
            )
            runtime.planner_raw_speeds.append(float(raw_sample["speeds"][0]))
            runtime.requested_speeds.append(requested_speed)
            runtime.committed_speeds.append(float(runtime.last_committed_speed))
            runtime.generation_boundaries.append(bool(generated_now))
            runtime.goal_distances.append(
                float(np.linalg.norm(runtime.controller.goal_position - qpos_by_agent[agent_id][:2]))
            )
            runtime.measured_root_speeds.append(float(np.linalg.norm(velocity_by_agent[agent_id])))
            runtime.terminal_predicted_stop_distances.append(
                float(debug["terminal_predicted_stop_distance"])
            )
            runtime.terminal_remaining_distances.append(
                float(debug["terminal_remaining_distance"])
            )
            runtime.terminal_lateral_errors.append(float(debug["terminal_lateral_error"]))

        if frame_index % (FPS * 2) == 0 or frame_index == len(sample_times) - 1:
            yielding = {
                agent_id: decisions[agent_id].yielding_to
                for agent_id in agent_ids
                if decisions[agent_id].yielding_to is not None
            }
            print(
                f"tick {frame_index + 1}/{len(sample_times)}, t={sim_time:.2f}s, "
                f"yielding={yielding}, elapsed={time.perf_counter() - inference_start:.1f}s"
            )
        if all(runtime.arrived for runtime in runtimes.values()):
            if all_arrived_time is None:
                all_arrived_time = sim_time
                print(f"all_agents_arrived: tick={frame_index}, t={sim_time:.3f}s")
            elif sim_time >= all_arrived_time + float(args.post_idle_seconds):
                print(f"post_idle_complete: tick={frame_index}, t={sim_time:.3f}s")
                break

    inference_seconds = time.perf_counter() - inference_start
    generated_seconds = max((len(runtime.qpos) - 1) / float(FPS) for runtime in runtimes.values())
    print(f"realtime_tick_inference_seconds: {inference_seconds:.3f}")
    print(f"realtime_tick_generated_seconds: {generated_seconds:.3f}")
    print(
        "realtime_tick_realtime_factor: "
        f"{(generated_seconds / inference_seconds if inference_seconds > 1e-9 else float('inf')):.3f}"
    )
    for runtime in runtimes.values():
        output = _save_runtime(
            runtime,
            shared_agent,
            paths_file,
            output_dir,
            repo,
            checkpoint_paths,
            motionbricks_dir,
            args,
        )
        print(f"realtime_tick_output: {output}")
    report = analyze_multi_agent_safety(
        paths_file,
        output_dir,
        safety_extra_clearance=float(args.dynamic_extra_clearance_meters),
        minimum_body_radius=float(args.g1_minimum_radius_meters),
    )
    report_path = save_safety_report(report, output_dir, suffix="realtime_tick")
    print(f"realtime_tick_safety_report: {report_path}")
    print(f"realtime_tick_collision_free: {report['collision_free']}")
    if args.fail_on_unsafe and not report["collision_free"]:
        raise RuntimeError(f"Realtime tick output is unsafe; see {report_path}")
    print("motionbricks_realtime_tick_ok: True")


if __name__ == "__main__":
    main()
