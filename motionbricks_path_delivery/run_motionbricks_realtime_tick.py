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

from motionbricks_path_adapter import PathTrajectory, load_path_trajectory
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


@dataclass
class AgentRuntime:
    agent_id: str
    body_radius: float
    planner_clearance: float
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
    safety_reasons: list[str] = field(default_factory=list)
    yielding_to: list[str] = field(default_factory=list)
    dynamic_clearances: list[float] = field(default_factory=list)
    generated_chunks: int = 0
    arrived: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--path-scale", type=float, default=1.0)
    parser.add_argument("--motion-time-scale", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--post-idle-seconds", type=float, default=3.0)
    parser.add_argument("--max-arrival-extension-seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lookahead-seconds", type=float, default=1.5)
    parser.add_argument("--min-lookahead-meters", type=float, default=0.35)
    parser.add_argument("--max-lookahead-meters", type=float, default=1.50)
    parser.add_argument("--position-gain", type=float, default=0.45)
    parser.add_argument("--max-position-gain", type=float, default=1.25)
    parser.add_argument("--arrival-tolerance-meters", type=float, default=0.20)
    parser.add_argument("--control-position-smoothing-seconds", type=float, default=0.45)
    parser.add_argument("--control-speed-smoothing-seconds", type=float, default=0.60)
    parser.add_argument("--turn-slowdown-degrees", type=float, default=18.0)
    parser.add_argument("--turn-slowdown-min-factor", type=float, default=0.65)
    parser.add_argument("--g1-minimum-radius-meters", type=float, default=0.25)
    parser.add_argument("--static-safety-extra-clearance-meters", type=float, default=0.0)
    parser.add_argument("--static-safety-horizon-seconds", type=float, default=0.90)
    parser.add_argument("--static-safety-response-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-extra-clearance-meters", type=float, default=0.08)
    parser.add_argument("--dynamic-horizon-seconds", type=float, default=1.8)
    parser.add_argument("--dynamic-response-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-acceleration-per-second", type=float, default=0.70)
    parser.add_argument("--dynamic-deceleration-per-second", type=float, default=1.80)
    parser.add_argument("--dynamic-release-ticks", type=int, default=12)
    parser.add_argument("--startup-ramp-seconds", type=float, default=0.45)
    parser.add_argument("--startup-min-speed-factor", type=float, default=0.25)
    parser.add_argument("--tempo-match-gain", type=float, default=1.0)
    parser.add_argument("--slow-walk-threshold", type=float, default=0.55)
    parser.add_argument("--idle-speed-threshold", type=float, default=0.05)
    parser.add_argument("--specific-target-mode", choices=["point", "trajectory"], default="trajectory")
    parser.add_argument("--specific-target-future-seconds", type=float, default=1.0)
    parser.add_argument("--specific-target-schedule-blend", type=float, default=0.35)
    parser.add_argument("--no-specific-target", action="store_true")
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
        terminal_idle_strategy="zero_velocity_walk",
        idle_speed_threshold=float(args.idle_speed_threshold),
        slow_walk_threshold=float(args.slow_walk_threshold),
        seed=int(args.seed),
        no_specific_target=bool(args.no_specific_target),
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
    paths_file: Path,
    agent_id: str,
    args: argparse.Namespace,
) -> AgentRuntime:
    source = load_path_trajectory(paths_file, agent_id).with_time_scale(
        float(args.motion_time_scale)
    )
    profile_id, radius, clearance = _load_agent_navigation_profile(
        paths_file,
        agent_id,
        minimum_radius=float(args.g1_minimum_radius_meters),
    )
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
        arrival_tolerance_meters=float(args.arrival_tolerance_meters),
        stop_after_seconds=max(float(args.post_idle_seconds), 0.0),
        turn_slowdown_degrees=float(args.turn_slowdown_degrees),
        turn_slowdown_min_factor=float(args.turn_slowdown_min_factor),
        use_curvature_constraints=True,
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
        original_trajectory=source,
        trajectory=trajectory,
        controller=controller,
        frames=shared_agent.frames,
        current_frame_idx=int(shared_agent._current_frame_idx),
        previous_input=None,
    )


def _apply_tick_decision(control: dict, debug: dict, decision: TickSafetyDecision) -> None:
    scale = float(decision.speed_scale)
    control["target_vel"] = control["target_vel"] * scale
    current_xy = np.asarray(debug["actual_position"], dtype=np.float32)
    nominal_target = np.asarray(debug["target_position"], dtype=np.float32)
    scaled_target = current_xy + (nominal_target - current_xy) * scale
    if "specific_target_positions" in control:
        positions = control["specific_target_positions"].clone()
        # MuJoCo ground coordinates are X/Y in qpos but X/Z in control tensors.
        current_xyz = torch.tensor([current_xy[0], 0.0, current_xy[1]], dtype=positions.dtype)
        positions = current_xyz.view(1, 1, 3) + (positions - current_xyz.view(1, 1, 3)) * scale
        control["specific_target_positions"] = positions
    debug["target_position"] = scaled_target
    debug["effective_desired_speed"] = float(debug["effective_desired_speed"]) * scale
    # Keep the locomotion token active while yielding. Repeated idle chunks are
    # intentionally avoided because the official agent does not regenerate an
    # idle-to-idle transition, which can produce a visually frozen wait.
    if decision.reason != "stationary" and decision.target_speed <= 0.05:
        clip_names = list(debug["agent_clip_names"])
        if "slow_walk" in clip_names:
            control["mode"] = torch.tensor([clip_names.index("slow_walk")], dtype=torch.int64)
        control["target_vel"] = torch.tensor([0.0], dtype=torch.float32)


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
    qpos = np.stack(runtime.qpos).astype(np.float32)
    positions, rotations = _convert_output(shared_agent, qpos, args.device)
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
        "tick_supervisor_speed_only": True,
        "tick_supervisor_heading_edits": False,
        "motion_time_scale": float(args.motion_time_scale),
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
        qpos_model_raw=qpos,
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
        control_progress_times=np.asarray(runtime.progress_times, dtype=np.float32),
        control_navigation_speed_scales=np.asarray(runtime.speed_scales, dtype=np.float32),
        control_safety_reasons=np.asarray(runtime.safety_reasons, dtype="U32"),
        control_yielding_to=np.asarray(runtime.yielding_to, dtype="U64"),
        control_dynamic_clearances=np.asarray(runtime.dynamic_clearances, dtype=np.float32),
        path_constraint_keypoint_world_xy=(runtime.controller.constraint_positions + origin[None, :]).astype(np.float32),
    )
    return output


def main() -> None:
    args = parse_args()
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

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    load_start = time.perf_counter()
    shared_agent, checkpoint_paths, motionbricks_dir = _load_official_agent(repo, args.device)
    print(f"official models loaded in {time.perf_counter() - load_start:.1f}s")
    runtimes = {
        agent_id: _create_runtime(shared_agent, paths_file, agent_id, args)
        for agent_id in agent_ids
    }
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
        acceleration_per_second=float(args.dynamic_acceleration_per_second),
        deceleration_per_second=float(args.dynamic_deceleration_per_second),
        release_ticks=int(args.dynamic_release_ticks),
    )
    maximum_route_end = max(runtime.trajectory.arrival_time for runtime in runtimes.values())
    end_time = maximum_route_end + float(args.post_idle_seconds) + float(args.max_arrival_extension_seconds)
    if args.max_seconds is not None:
        end_time = min(end_time, max(float(args.max_seconds), 1.0 / FPS))
    sample_times = np.arange(int(math.floor(end_time * FPS)) + 1, dtype=np.float32) / float(FPS)
    control_args = _control_args(args)
    print(f"realtime_tick_agents: {agent_ids}")
    print(f"realtime_tick_frames: {len(sample_times)}")
    print("realtime_tick_model_sharing: one official model, independent frame buffers")
    inference_start = time.perf_counter()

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
            )
            _deactivate(shared_agent, runtime)

        decisions = supervisor.step(intents, priority_order=agent_ids)
        for agent_id in agent_ids:
            runtime = runtimes[agent_id]
            control, debug = nominal[agent_id]
            decision = decisions[agent_id]
            debug["agent_clip_names"] = list(shared_agent._clip_holder.CLIPS.keys())
            _apply_tick_decision(control, debug, decision)
            _activate(shared_agent, runtime)
            features_before = shared_agent.frames["model_features"]
            with torch.no_grad():
                shared_agent.generate_new_frames(control, controller_dt=CONTROL_FRAMES / FPS)
            if shared_agent.frames["model_features"] is not features_before:
                runtime.generated_chunks += 1
            _deactivate(shared_agent, runtime)
            runtime.desired_positions.append(np.asarray(debug["desired_position"], dtype=np.float32))
            runtime.target_positions.append(np.asarray(debug["target_position"], dtype=np.float32))
            runtime.desired_speeds.append(float(debug["effective_desired_speed"]))
            runtime.control_states.append(str(debug["control_state"]))
            runtime.progress_times.append(float(debug["segment_end_time"]))
            runtime.arrived = bool(debug["arrived"])
            runtime.speed_scales.append(float(decision.speed_scale))
            runtime.safety_reasons.append(decision.reason)
            runtime.yielding_to.append(decision.yielding_to or "")
            runtime.dynamic_clearances.append(
                float("nan")
                if decision.predicted_clearance_meters is None
                else float(decision.predicted_clearance_meters)
            )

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
        if sim_time >= maximum_route_end and all(runtime.arrived for runtime in runtimes.values()):
            print(f"all_agents_arrived: tick={frame_index}, t={sim_time:.3f}s")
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
