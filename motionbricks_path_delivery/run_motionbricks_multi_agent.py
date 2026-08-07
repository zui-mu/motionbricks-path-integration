"""Run the unchanged official MotionBricks chain for every planner agent.

Each agent gets its own NPZ. The model is still the official root -> pose ->
VQVAE chain; this script only repeats the external path-control adapter for
the independent trajectories found in paths.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from motionbricks_path_adapter import load_path_trajectory
from multi_agent_coordinator import (
    build_predictive_departure_delays,
    build_predictive_schedules,
    merge_departure_delays,
    merge_predictive_schedules,
    save_departure_delays,
    save_predictive_schedules,
)
from multi_agent_safety import analyze_multi_agent_safety, save_safety_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-mode",
        choices=["offline_iterative", "realtime_tick"],
        default="offline_iterative",
        help=(
            "offline_iterative preserves the established baseline. realtime_tick "
            "runs all MotionBricks contexts in one synchronized game-style loop."
        ),
    )
    parser.add_argument("--paths", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--path-scale", type=float, default=1.0)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional short-run duration. Currently used by realtime_tick mode.",
    )
    parser.add_argument("--max-arrival-extension-seconds", type=float, default=8.0)
    parser.add_argument(
        "--post-idle-seconds",
        type=float,
        default=3.0,
        help=(
            "When terminal-idle sync is enabled, this is the extra idle time "
            "after the last agent arrives. Otherwise each agent idles this "
            "many seconds after its own arrival."
        ),
    )
    parser.add_argument(
        "--sync-terminal-idle-to-scene-end",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Extend early-arriving agents' terminal idle so every agent ends "
            "on the same scene frame."
        ),
    )
    parser.add_argument(
        "--terminal-idle-strategy",
        choices=["official_idle_postprocess", "zero_velocity_walk"],
        default="official_idle_postprocess",
        help=(
            "How each agent generates terminal waiting frames. "
            "zero_velocity_walk keeps MotionBricks in recursive zero-speed locomotion controls; "
            "official_idle_postprocess uses the earlier idle-token plus optional post-processing path."
        ),
    )
    parser.add_argument("--terminal-idle-lock-facing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--terminal-idle-lock-position", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--terminal-idle-root-brake", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--terminal-idle-hold", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--terminal-idle-anchor", choices=["generated", "goal"], default="generated")
    parser.add_argument("--terminal-idle-hold-blend-frames", type=int, default=24)
    parser.add_argument("--terminal-idle-stabilize-delay-seconds", type=float, default=0.60)
    parser.add_argument("--terminal-idle-freeze-lower-body", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--terminal-idle-freeze-mode",
        choices=["feet_only", "legs_no_pelvis", "full_lower"],
        default="legs_no_pelvis",
    )
    parser.add_argument("--terminal-idle-upper-sway", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--terminal-idle-upper-sway-amplitude", type=float, default=0.050)
    parser.add_argument("--terminal-idle-upper-sway-frequency", type=float, default=0.18)
    parser.add_argument("--terminal-idle-smooth-upper-body", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--terminal-idle-upper-smooth-alpha", type=float, default=0.16)
    parser.add_argument("--terminal-idle-upper-motion-scale", type=float, default=1.45)
    parser.add_argument(
        "--continuous-official-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep long departure waits moving by refreshing official MotionBricks idle chunks.",
    )
    parser.add_argument("--lookahead-seconds", type=float, default=1.5)
    parser.add_argument("--position-gain", type=float, default=0.45)
    parser.add_argument("--open-loop-time-control", action="store_true")
    parser.add_argument("--min-lookahead-meters", type=float, default=0.35)
    parser.add_argument("--max-lookahead-meters", type=float, default=1.50)
    parser.add_argument("--max-position-gain", type=float, default=1.25)
    parser.add_argument("--arrival-tolerance-meters", type=float, default=0.20)
    parser.add_argument("--segment-length", type=float, default=0.0)
    parser.add_argument("--turn-split-degrees", type=float, default=35.0)
    parser.add_argument("--control-position-smoothing-seconds", type=float, default=0.75)
    parser.add_argument("--control-speed-smoothing-seconds", type=float, default=0.80)
    parser.add_argument("--initial-facing", choices=["path", "clip"], default="path")
    parser.add_argument("--static-safety", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--g1-minimum-radius-meters", type=float, default=0.25)
    parser.add_argument(
        "--static-safety-extra-clearance-meters",
        type=float,
        default=0.0,
        help=(
            "Hard runtime margin beyond the planner's effective G1 radius. "
            "The planner clearance remains a preferred buffer and is reported "
            "separately; treating it as another hard radius causes oscillation "
            "in narrow but physically passable corridors."
        ),
    )
    parser.add_argument("--static-safety-horizon-seconds", type=float, default=0.90)
    parser.add_argument("--static-safety-response-seconds", type=float, default=0.35)
    parser.add_argument(
        "--coordinated-safety",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Refine controls from actual MotionBricks root predictions instead of "
            "using manual start delays. Each rerun remains one continuous model session."
        ),
    )
    parser.add_argument("--coordination-max-passes", type=int, default=2)
    parser.add_argument(
        "--coordination-strategy",
        choices=["departure_reservation", "speed_schedule"],
        default="departure_reservation",
        help=(
            "departure_reservation keeps post-departure MotionBricks controls nominal and "
            "resolves predicted conflicts by letting one agent idle at its start; "
            "speed_schedule retains the legacy along-path slowdown behavior."
        ),
    )
    parser.add_argument("--coordination-horizon-seconds", type=float, default=1.2)
    parser.add_argument("--coordination-lead-seconds", type=float, default=1.5)
    parser.add_argument("--coordination-minimum-speed-scale", type=float, default=0.30)
    parser.add_argument("--coordination-extra-clearance-meters", type=float, default=0.08)
    parser.add_argument(
        "--dynamic-light-turn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In realtime_tick mode, allow small stable direction edits when slowdown would freeze an agent.",
    )
    parser.add_argument(
        "--dynamic-light-turn-angles-degrees",
        type=float,
        nargs="+",
        default=[2.0, -2.0, 4.0, -4.0, 6.0, -6.0, 8.0, -8.0, 10.0, -10.0, 12.0, -12.0, 15.0, -15.0, 18.0, -18.0],
    )
    parser.add_argument("--dynamic-light-turn-extra-clearance-meters", type=float, default=0.04)
    parser.add_argument("--dynamic-light-turn-hard-extra-clearance-meters", type=float, default=0.01)
    parser.add_argument("--dynamic-light-turn-trend-window-seconds", type=float, default=0.35)
    parser.add_argument("--dynamic-light-turn-min-trend-gain-meters", type=float, default=0.015)
    parser.add_argument("--dynamic-light-turn-max-lateral-deviation-meters", type=float, default=0.45)
    parser.add_argument("--dynamic-light-turn-hold-ticks", type=int, default=16)
    parser.add_argument("--dynamic-stationary-obstacle-horizon-seconds", type=float, default=2.8)
    parser.add_argument("--coordination-delay-step-seconds", type=float, default=0.25)
    parser.add_argument("--coordination-maximum-delay-seconds", type=float, default=8.0)
    parser.add_argument("--coordination-maximum-total-delay-seconds", type=float, default=16.0)
    parser.add_argument("--coordination-shared-corridor-minimum-length", type=float, default=1.8)
    parser.add_argument("--coordination-shared-corridor-buffer-seconds", type=float, default=0.6)
    parser.add_argument("--safety-aware-smoothing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control-max-smoothing-deviation-meters", type=float, default=0.14)
    parser.add_argument("--control-turn-preserve-degrees", type=float, default=18.0)
    parser.add_argument("--control-turn-preserve-radius-meters", type=float, default=0.85)
    parser.add_argument(
        "--motion-time-scale",
        type=float,
        default=1.0,
        help=(
            "Uniformly scale each agent's planner clock before MotionBricks inference. "
            "This slows the whole scenario down without changing relative agent order."
        ),
    )
    parser.add_argument(
        "--speed-policy",
        choices=["time-scale", "reject"],
        default="time-scale",
        help=(
            "For realtime_tick, uniformly slow the scene when a planner speed "
            "exceeds the MotionBricks walk gait, or reject that input."
        ),
    )
    parser.add_argument("--max-walk-speed", type=float, default=1.40)
    parser.add_argument("--terminal-deceleration-distance-meters", type=float, default=0.90)
    parser.add_argument("--terminal-capture-speed-mps", type=float, default=0.32)
    parser.add_argument("--terminal-min-approach-speed-mps", type=float, default=0.18)
    parser.add_argument("--terminal-max-settle-seconds", type=float, default=1.20)
    parser.add_argument(
        "--start-delays-json",
        default="{}",
        help='Optional JSON object mapping agent ids to start delays, e.g. {"person_5": 1.2}.',
    )
    parser.add_argument("--start-delay-mode", choices=["soft", "hard"], default="soft")
    parser.add_argument("--start-delay-soft-factor", type=float, default=0.25)
    parser.add_argument("--start-prep-seconds", type=float, default=0.85)
    parser.add_argument("--start-prep-min-speed", type=float, default=0.34)
    parser.add_argument("--start-prep-target-horizon-seconds", type=float, default=0.65)
    parser.add_argument("--speed-schedule-correction", type=float, default=0.0)
    parser.add_argument("--speed-schedule-min-factor", type=float, default=0.75)
    parser.add_argument("--speed-schedule-max-factor", type=float, default=1.25)
    parser.add_argument("--tempo-match-gain", type=float, default=1.0)
    parser.add_argument(
        "--tempo-gains-json",
        default="{}",
        help='Optional JSON object mapping agent ids to extra tempo gains, e.g. {"person_5": 1.15}.',
    )
    parser.add_argument("--turn-slowdown-degrees", type=float, default=18.0)
    parser.add_argument("--turn-slowdown-min-factor", type=float, default=0.65)
    parser.add_argument("--path-constraints", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--constraint-turn-degrees", type=float, default=22.0)
    parser.add_argument("--constraint-min-spacing-meters", type=float, default=0.70)
    parser.add_argument("--constraint-capture-radius-meters", type=float, default=0.28)
    parser.add_argument("--constraint-lookahead-meters", type=float, default=2.20)
    parser.add_argument("--constraint-slowdown-radius-meters", type=float, default=0.85)
    parser.add_argument("--constraint-speed-factor", type=float, default=1.0)
    parser.add_argument("--constraint-target-blend", type=float, default=0.72)
    parser.add_argument("--startup-ramp-seconds", type=float, default=0.45)
    parser.add_argument("--startup-min-speed-factor", type=float, default=0.25)
    parser.add_argument("--root-lock-to-planned-path", action="store_true")
    parser.add_argument("--foot-planting", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--foot-planting-height-margin", type=float, default=0.030)
    parser.add_argument("--foot-planting-min-contact-frames", type=int, default=4)
    parser.add_argument("--foot-planting-smoothing-alpha", type=float, default=0.40)
    parser.add_argument("--foot-planting-max-offset", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-specific-target", action="store_true")
    parser.add_argument(
        "--specific-target-mode",
        choices=["point", "trajectory"],
        default="trajectory",
        help=(
            "Forwarded to each agent: trajectory gives MotionBricks a moving "
            "future target window instead of repeating one static target point."
        ),
    )
    parser.add_argument("--specific-target-future-seconds", type=float, default=1.0)
    parser.add_argument("--specific-target-schedule-blend", type=float, default=0.35)
    parser.add_argument(
        "--multi-agent-safety",
        choices=["off", "report", "auto-root-lock"],
        default="report",
        help=(
            "Validate actual MotionBricks root trajectories against planner radii. "
            "Default 'report' preserves natural MotionBricks output. "
            "'auto-root-lock' is an explicit fallback that may introduce foot sliding."
        ),
    )
    parser.add_argument(
        "--safety-extra-clearance",
        type=float,
        default=0.0,
        help="Additional clearance in meters used only by the MotionBricks root safety check.",
    )
    parser.add_argument(
        "--safety-max-rerun-passes",
        type=int,
        default=3,
        help="Maximum iterative root-lock safety rerun passes after the initial multi-agent generation.",
    )
    parser.add_argument(
        "--fail-on-unsafe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Return a failure after saving diagnostics when final generated roots are unsafe.",
    )
    return parser.parse_args()


def _agent_output_path(output_dir: Path, agent_id: str) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in agent_id)
    return output_dir / f"motionbricks_{safe_id}_full.npz"


def _run_agent(
    *,
    args: argparse.Namespace,
    paths: Path,
    output_dir: Path,
    repo: Path,
    agent_id: str,
    agent_index: int,
    force_root_lock: bool,
    post_idle_seconds: float,
    start_delay_seconds: float,
    tempo_gain: float,
    navigation_schedule: Path | None = None,
) -> Path:
    single_runner = Path(__file__).with_name("run_motionbricks_path_inference.py")
    output = _agent_output_path(output_dir, agent_id)
    command = [
        sys.executable,
        str(single_runner),
        "--paths",
        str(paths),
        "--agent",
        agent_id,
        "--repo",
        str(repo),
        "--output",
        str(output),
        "--device",
        args.device,
        "--path-scale",
        str(args.path_scale),
        "--max-arrival-extension-seconds",
        str(args.max_arrival_extension_seconds),
        "--post-idle-seconds",
        str(post_idle_seconds),
        "--terminal-idle-strategy",
        args.terminal_idle_strategy,
        "--terminal-idle-anchor",
        args.terminal_idle_anchor,
        "--terminal-idle-hold-blend-frames",
        str(args.terminal_idle_hold_blend_frames),
        "--terminal-idle-stabilize-delay-seconds",
        str(args.terminal_idle_stabilize_delay_seconds),
        "--terminal-idle-freeze-mode",
        args.terminal_idle_freeze_mode,
        "--terminal-idle-upper-sway-amplitude",
        str(args.terminal_idle_upper_sway_amplitude),
        "--terminal-idle-upper-sway-frequency",
        str(args.terminal_idle_upper_sway_frequency),
        "--terminal-idle-upper-smooth-alpha",
        str(args.terminal_idle_upper_smooth_alpha),
        "--terminal-idle-upper-motion-scale",
        str(args.terminal_idle_upper_motion_scale),
        "--lookahead-seconds",
        str(args.lookahead_seconds),
        "--position-gain",
        str(args.position_gain),
        "--min-lookahead-meters",
        str(args.min_lookahead_meters),
        "--max-lookahead-meters",
        str(args.max_lookahead_meters),
        "--max-position-gain",
        str(args.max_position_gain),
        "--arrival-tolerance-meters",
        str(args.arrival_tolerance_meters),
        "--segment-length",
        str(args.segment_length),
        "--turn-split-degrees",
        str(args.turn_split_degrees),
        "--control-position-smoothing-seconds",
        str(args.control_position_smoothing_seconds),
        "--control-speed-smoothing-seconds",
        str(args.control_speed_smoothing_seconds),
        "--initial-facing",
        args.initial_facing,
        "--g1-minimum-radius-meters",
        str(args.g1_minimum_radius_meters),
        "--static-safety-extra-clearance-meters",
        str(args.static_safety_extra_clearance_meters),
        "--static-safety-horizon-seconds",
        str(args.static_safety_horizon_seconds),
        "--static-safety-response-seconds",
        str(args.static_safety_response_seconds),
        "--control-max-smoothing-deviation-meters",
        str(args.control_max_smoothing_deviation_meters),
        "--control-turn-preserve-degrees",
        str(args.control_turn_preserve_degrees),
        "--control-turn-preserve-radius-meters",
        str(args.control_turn_preserve_radius_meters),
        "--motion-time-scale",
        str(args.motion_time_scale),
        "--speed-policy",
        str(args.speed_policy),
        "--max-walk-speed",
        str(args.max_walk_speed),
        "--start-delay-seconds",
        str(start_delay_seconds),
        "--start-delay-mode",
        args.start_delay_mode,
        "--start-delay-soft-factor",
        str(args.start_delay_soft_factor),
        "--start-prep-seconds",
        str(args.start_prep_seconds),
        "--start-prep-min-speed",
        str(args.start_prep_min_speed),
        "--start-prep-target-horizon-seconds",
        str(args.start_prep_target_horizon_seconds),
        "--speed-schedule-correction",
        str(args.speed_schedule_correction),
        "--speed-schedule-min-factor",
        str(args.speed_schedule_min_factor),
        "--speed-schedule-max-factor",
        str(args.speed_schedule_max_factor),
        "--tempo-match-gain",
        str(args.tempo_match_gain * tempo_gain),
        "--turn-slowdown-degrees",
        str(args.turn_slowdown_degrees),
        "--turn-slowdown-min-factor",
        str(args.turn_slowdown_min_factor),
        "--constraint-turn-degrees",
        str(args.constraint_turn_degrees),
        "--constraint-min-spacing-meters",
        str(args.constraint_min_spacing_meters),
        "--constraint-capture-radius-meters",
        str(args.constraint_capture_radius_meters),
        "--constraint-lookahead-meters",
        str(args.constraint_lookahead_meters),
        "--constraint-slowdown-radius-meters",
        str(args.constraint_slowdown_radius_meters),
        "--constraint-speed-factor",
        str(args.constraint_speed_factor),
        "--constraint-target-blend",
        str(args.constraint_target_blend),
        "--startup-ramp-seconds",
        str(args.startup_ramp_seconds),
        "--startup-min-speed-factor",
        str(args.startup_min_speed_factor),
        "--foot-planting-height-margin",
        str(args.foot_planting_height_margin),
        "--foot-planting-min-contact-frames",
        str(args.foot_planting_min_contact_frames),
        "--foot-planting-smoothing-alpha",
        str(args.foot_planting_smoothing_alpha),
        "--foot-planting-max-offset",
        str(args.foot_planting_max_offset),
        "--seed",
        str(args.seed + agent_index * 100000),
        "--specific-target-mode",
        args.specific_target_mode,
        "--specific-target-future-seconds",
        str(args.specific_target_future_seconds),
        "--specific-target-schedule-blend",
        str(args.specific_target_schedule_blend),
    ]
    if not args.continuous_official_idle:
        command.append("--no-continuous-official-idle")
    if not args.path_constraints:
        command.append("--no-path-constraints")
    if not args.terminal_idle_hold:
        command.append("--no-terminal-idle-hold")
    if not args.terminal_idle_lock_facing:
        command.append("--no-terminal-idle-lock-facing")
    if not args.terminal_idle_lock_position:
        command.append("--no-terminal-idle-lock-position")
    if not args.terminal_idle_root_brake:
        command.append("--no-terminal-idle-root-brake")
    if not args.terminal_idle_freeze_lower_body:
        command.append("--no-terminal-idle-freeze-lower-body")
    if not args.terminal_idle_upper_sway:
        command.append("--no-terminal-idle-upper-sway")
    if not args.terminal_idle_smooth_upper_body:
        command.append("--no-terminal-idle-smooth-upper-body")
    if args.root_lock_to_planned_path or force_root_lock:
        command.append("--root-lock-to-planned-path")
    if args.foot_planting:
        command.append("--foot-planting")
    if args.no_specific_target:
        command.append("--no-specific-target")
    if args.max_seconds is not None:
        command.extend(["--max-seconds", str(args.max_seconds)])
    if args.open_loop_time_control:
        command.append("--open-loop-time-control")
    if not args.safety_aware_smoothing:
        command.append("--no-safety-aware-smoothing")
    if not args.static_safety:
        command.append("--no-static-safety")
    if navigation_schedule is not None:
        command.extend(["--navigation-schedule", str(navigation_schedule)])
    print(
        f"agent {agent_index + 1}: {agent_id}"
        + f" (post-idle {post_idle_seconds:.3f}s)"
        + (f" (start-delay {start_delay_seconds:.3f}s)" if start_delay_seconds > 0.0 else "")
        + (f" (tempo-gain {tempo_gain:.3f})" if abs(tempo_gain - 1.0) > 1e-6 else "")
        + (" (root-lock safety rerun)" if force_root_lock and not args.root_lock_to_planned_path else "")
    )
    subprocess.run(command, check=True, cwd=str(single_runner.parent))
    return output


def _agent_arrival_times(paths: Path, agents: list[dict]) -> dict[str, float]:
    arrivals: dict[str, float] = {}
    for index, agent in enumerate(agents):
        agent_id = str(agent.get("id", index))
        trajectory = load_path_trajectory(paths, agent_id)
        arrivals[agent_id] = float(trajectory.arrival_time)
    return arrivals


def _start_delays(args: argparse.Namespace, agents: list[dict]) -> dict[str, float]:
    try:
        raw = json.loads(args.start_delays_json)
    except json.JSONDecodeError as error:
        # PowerShell Start-Process may strip quotes inside an ArgumentList
        # item, turning {"person_5":1.2} into {person_5:1.2}.  Accept that
        # compact form too so scripted Windows runs stay robust.
        text = str(args.start_delays_json).strip()
        loose: dict[str, float] = {}
        if text.startswith("{") and text.endswith("}"):
            body = text[1:-1].strip()
            if body:
                for item in body.split(","):
                    if ":" not in item:
                        raise ValueError(f"--start-delays-json is not valid JSON: {error}") from error
                    key, value = item.split(":", 1)
                    key = key.strip().strip("\"'")
                    loose[key] = float(value.strip())
        raw = loose
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("--start-delays-json must be a JSON object")
    delays: dict[str, float] = {}
    for index, agent in enumerate(agents):
        agent_id = str(agent.get("id", index))
        value = raw.get(agent_id, raw.get(str(index), 0.0))
        delays[agent_id] = max(float(value), 0.0)
    return delays


def _loose_json_mapping(text: str, *, option_name: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        # PowerShell Start-Process may strip quotes inside an ArgumentList
        # item, turning {"person_5":1.2} into {person_5:1.2}. Accept that
        # compact form too so scripted Windows runs stay robust.
        text = str(text).strip()
        loose: dict[str, float] = {}
        if text.startswith("{") and text.endswith("}"):
            body = text[1:-1].strip()
            if body:
                for item in body.split(","):
                    if ":" not in item:
                        raise ValueError(f"{option_name} is not valid JSON: {error}") from error
                    key, raw_value = item.split(":", 1)
                    key = key.strip().strip("\"'")
                    loose[key] = float(raw_value.strip())
        value = loose
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError(f"{option_name} must be a JSON object")
    return value


def _tempo_gains(args: argparse.Namespace, agents: list[dict]) -> dict[str, float]:
    raw = _loose_json_mapping(args.tempo_gains_json, option_name="--tempo-gains-json")
    gains: dict[str, float] = {}
    for index, agent in enumerate(agents):
        agent_id = str(agent.get("id", index))
        value = raw.get(agent_id, raw.get(str(index), 1.0))
        gains[agent_id] = max(float(value), 0.05)
    return gains


def _effective_start_lag(args: argparse.Namespace, delay_seconds: float) -> float:
    # Both modes now reserve the full interval at the start. ``soft`` only
    # changes the model-native preparation during the final ramp; it no longer
    # advances the route clock while the visible root is held in idle.
    return max(float(delay_seconds), 0.0)


def _run_realtime_tick(args: argparse.Namespace) -> None:
    runner = Path(__file__).with_name("run_motionbricks_realtime_tick.py")
    command = [
        sys.executable,
        str(runner),
        "--paths",
        str(Path(args.paths).expanduser().resolve()),
        "--output-dir",
        str(Path(args.output_dir).expanduser().resolve()),
        "--repo",
        str(Path(args.repo).expanduser().resolve()),
        "--device",
        args.device,
        "--path-scale",
        str(args.path_scale),
        "--motion-time-scale",
        str(args.motion_time_scale),
        "--post-idle-seconds",
        str(args.post_idle_seconds),
        "--max-arrival-extension-seconds",
        str(args.max_arrival_extension_seconds),
        "--seed",
        str(args.seed),
        "--lookahead-seconds",
        str(args.lookahead_seconds),
        "--min-lookahead-meters",
        str(args.min_lookahead_meters),
        "--max-lookahead-meters",
        str(args.max_lookahead_meters),
        "--position-gain",
        str(args.position_gain),
        "--max-position-gain",
        str(args.max_position_gain),
        "--arrival-tolerance-meters",
        str(args.arrival_tolerance_meters),
        "--terminal-deceleration-distance-meters",
        str(args.terminal_deceleration_distance_meters),
        "--terminal-capture-speed-mps",
        str(args.terminal_capture_speed_mps),
        "--terminal-min-approach-speed-mps",
        str(args.terminal_min_approach_speed_mps),
        "--terminal-max-settle-seconds",
        str(args.terminal_max_settle_seconds),
        "--control-position-smoothing-seconds",
        str(args.control_position_smoothing_seconds),
        "--control-speed-smoothing-seconds",
        str(args.control_speed_smoothing_seconds),
        "--turn-slowdown-degrees",
        str(args.turn_slowdown_degrees),
        "--turn-slowdown-min-factor",
        str(args.turn_slowdown_min_factor),
        "--g1-minimum-radius-meters",
        str(args.g1_minimum_radius_meters),
        "--static-safety-extra-clearance-meters",
        str(args.static_safety_extra_clearance_meters),
        "--static-safety-horizon-seconds",
        str(args.static_safety_horizon_seconds),
        "--static-safety-response-seconds",
        str(args.static_safety_response_seconds),
        "--dynamic-extra-clearance-meters",
        str(args.coordination_extra_clearance_meters),
        "--dynamic-horizon-seconds",
        str(max(args.coordination_horizon_seconds, 1.2)),
        "--dynamic-release-ticks",
        str(max(8, int(round(args.coordination_lead_seconds * 8.0)))),
        "--dynamic-light-turn" if args.dynamic_light_turn else "--no-dynamic-light-turn",
        "--dynamic-light-turn-angles-degrees",
        *[str(value) for value in args.dynamic_light_turn_angles_degrees],
        "--dynamic-light-turn-extra-clearance-meters",
        str(args.dynamic_light_turn_extra_clearance_meters),
        "--dynamic-light-turn-hard-extra-clearance-meters",
        str(args.dynamic_light_turn_hard_extra_clearance_meters),
        "--dynamic-light-turn-trend-window-seconds",
        str(args.dynamic_light_turn_trend_window_seconds),
        "--dynamic-light-turn-min-trend-gain-meters",
        str(args.dynamic_light_turn_min_trend_gain_meters),
        "--dynamic-light-turn-max-lateral-deviation-meters",
        str(args.dynamic_light_turn_max_lateral_deviation_meters),
        "--dynamic-light-turn-hold-ticks",
        str(args.dynamic_light_turn_hold_ticks),
        "--dynamic-stationary-obstacle-horizon-seconds",
        str(args.dynamic_stationary_obstacle_horizon_seconds),
        "--startup-ramp-seconds",
        str(args.startup_ramp_seconds),
        "--startup-min-speed-factor",
        str(args.startup_min_speed_factor),
        "--tempo-match-gain",
        str(args.tempo_match_gain),
        "--specific-target-mode",
        args.specific_target_mode,
        "--specific-target-future-seconds",
        str(args.specific_target_future_seconds),
        "--specific-target-schedule-blend",
        str(args.specific_target_schedule_blend),
    ]
    if args.no_specific_target:
        command.append("--no-specific-target")
    if args.max_seconds is not None:
        command.extend(["--max-seconds", str(args.max_seconds)])
    if not args.fail_on_unsafe:
        command.append("--no-fail-on-unsafe")
    print("runtime_mode: realtime_tick")
    subprocess.run(command, check=True, cwd=str(runner.parent))


def main() -> None:
    args = parse_args()
    if args.runtime_mode == "realtime_tick":
        _run_realtime_tick(args)
        return
    paths = Path(args.paths).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    repo = Path(args.repo).expanduser().resolve()
    with paths.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)
    agents = document.get("agents") if isinstance(document, dict) else None
    if not isinstance(agents, list) or not agents:
        raise ValueError("paths JSON must contain a non-empty agents array")

    output_dir.mkdir(parents=True, exist_ok=True)
    arrivals = _agent_arrival_times(paths, agents)
    delays = _start_delays(args, agents)
    if args.coordinated_safety and any(value > 0.0 for value in delays.values()):
        print(
            "coordinated_safety: ignoring legacy manual start delays; "
            "yield timing will be derived from actual MotionBricks root predictions"
        )
        delays = {agent_id: 0.0 for agent_id in delays}
    tempo_gains = _tempo_gains(args, agents)
    effective_arrivals = {
        agent_id: arrivals[agent_id] + _effective_start_lag(args, delays.get(agent_id, 0.0))
        for agent_id in arrivals
    }
    latest_arrival = max(effective_arrivals.values())
    scene_end_time = latest_arrival + max(float(args.post_idle_seconds), 0.0)
    print(f"multi_agent_count: {len(agents)}")
    print(f"latest_arrival_time: {latest_arrival:.3f}s")
    if args.sync_terminal_idle_to_scene_end:
        print(f"synced_scene_end_time: {scene_end_time:.3f}s")
    else:
        print(f"per_agent_post_idle_seconds: {args.post_idle_seconds:.3f}s")
    for index, agent in enumerate(agents):
        agent_id = str(agent.get("id", index))
        post_idle_seconds = (
            max(0.0, scene_end_time - effective_arrivals[agent_id])
            if args.sync_terminal_idle_to_scene_end
            else max(float(args.post_idle_seconds), 0.0)
        )
        print(f"agent {index + 1}/{len(agents)}")
        _run_agent(
            args=args,
            paths=paths,
            output_dir=output_dir,
            repo=repo,
            agent_id=agent_id,
            agent_index=index,
            force_root_lock=False,
            post_idle_seconds=post_idle_seconds,
            start_delay_seconds=delays.get(agent_id, 0.0),
            tempo_gain=tempo_gains.get(agent_id, 1.0),
            navigation_schedule=None,
        )

    if args.coordinated_safety:
        max_passes = max(0, int(args.coordination_max_passes))
        if args.coordination_strategy == "departure_reservation":
            cumulative_departures: dict | None = None
            for pass_index in range(max_passes):
                correction_document = build_predictive_departure_delays(
                    paths,
                    output_dir,
                    minimum_body_radius=args.g1_minimum_radius_meters,
                    extra_clearance=args.coordination_extra_clearance_meters,
                    delay_step_seconds=args.coordination_delay_step_seconds,
                    maximum_delay_seconds=args.coordination_maximum_delay_seconds,
                    shared_corridor_minimum_length=args.coordination_shared_corridor_minimum_length,
                    shared_corridor_temporal_buffer=args.coordination_shared_corridor_buffer_seconds,
                )
                departure_document = merge_departure_delays(
                    cumulative_departures,
                    correction_document,
                    maximum_total_delay_seconds=args.coordination_maximum_total_delay_seconds,
                )
                cumulative_departures = departure_document
                departure_path = save_departure_delays(departure_document, output_dir)
                events = correction_document.get("events", [])
                affected = {
                    agent_id
                    for agent_id, record in correction_document["agents"].items()
                    if float(record.get("added_start_delay_seconds", 0.0)) > 1e-6
                }
                print(
                    f"coordination_pass: {pass_index + 1}/{max_passes}, "
                    f"predicted_events={len(events)}, affected={sorted(affected)}, "
                    f"departure_schedule={departure_path}"
                )
                if not events or not affected:
                    break

                total_delays = {
                    agent_id: float(record.get("start_delay_seconds", 0.0))
                    for agent_id, record in departure_document["agents"].items()
                }
                coordinated_arrivals = {
                    agent_id: arrivals[agent_id] + total_delays.get(agent_id, 0.0)
                    for agent_id in arrivals
                }
                coordinated_scene_end = max(coordinated_arrivals.values()) + max(
                    float(args.post_idle_seconds), 0.0
                )
                for index, agent in enumerate(agents):
                    agent_id = str(agent.get("id", index))
                    if agent_id not in affected:
                        continue
                    _run_agent(
                        args=args,
                        paths=paths,
                        output_dir=output_dir,
                        repo=repo,
                        agent_id=agent_id,
                        agent_index=index,
                        force_root_lock=False,
                        post_idle_seconds=(
                            max(0.0, coordinated_scene_end - coordinated_arrivals[agent_id])
                            if args.sync_terminal_idle_to_scene_end
                            else max(float(args.post_idle_seconds), 0.0)
                        ),
                        start_delay_seconds=total_delays.get(agent_id, 0.0),
                        tempo_gain=tempo_gains.get(agent_id, 1.0),
                        navigation_schedule=None,
                    )
                if args.multi_agent_safety != "off":
                    pass_report = analyze_multi_agent_safety(
                        paths,
                        output_dir,
                        safety_extra_clearance=args.safety_extra_clearance,
                        minimum_body_radius=args.g1_minimum_radius_meters,
                    )
                    pass_report_path = save_safety_report(
                        pass_report,
                        output_dir,
                        suffix=f"coordination_pass_{pass_index + 1}",
                    )
                    print(f"coordination_safety_report: {pass_report_path}")
                    print(
                        "coordination_dynamic_collision_free: "
                        f"{pass_report['dynamic_collision_free']}"
                    )
                    if pass_report["dynamic_collision_free"]:
                        break

            # Synchronize all terminal idles to the final reserved scene end.
            # This is a full deterministic rerun, never animation splicing.
            if cumulative_departures is not None:
                final_delays = {
                    agent_id: float(record.get("start_delay_seconds", 0.0))
                    for agent_id, record in cumulative_departures["agents"].items()
                }
                if any(delay > 1e-6 for delay in final_delays.values()):
                    final_arrivals = {
                        agent_id: arrivals[agent_id] + final_delays.get(agent_id, 0.0)
                        for agent_id in arrivals
                    }
                    final_scene_end = max(final_arrivals.values()) + max(
                        float(args.post_idle_seconds), 0.0
                    )
                    print(
                        "coordination_final_sync: "
                        f"scene_end={final_scene_end:.3f}s, delays={final_delays}"
                    )
                    for index, agent in enumerate(agents):
                        agent_id = str(agent.get("id", index))
                        _run_agent(
                            args=args,
                            paths=paths,
                            output_dir=output_dir,
                            repo=repo,
                            agent_id=agent_id,
                            agent_index=index,
                            force_root_lock=False,
                            post_idle_seconds=(
                                max(0.0, final_scene_end - final_arrivals[agent_id])
                                if args.sync_terminal_idle_to_scene_end
                                else max(float(args.post_idle_seconds), 0.0)
                            ),
                            start_delay_seconds=final_delays.get(agent_id, 0.0),
                            tempo_gain=tempo_gains.get(agent_id, 1.0),
                            navigation_schedule=None,
                        )
        else:
            cumulative_schedule: dict | None = None
            for pass_index in range(max_passes):
                correction_document = build_predictive_schedules(
                    paths,
                    output_dir,
                    minimum_body_radius=args.g1_minimum_radius_meters,
                    extra_clearance=args.coordination_extra_clearance_meters,
                    horizon_seconds=args.coordination_horizon_seconds,
                    lead_seconds=args.coordination_lead_seconds,
                    minimum_speed_scale=args.coordination_minimum_speed_scale,
                )
                schedule_document = merge_predictive_schedules(
                    cumulative_schedule,
                    correction_document,
                    absolute_minimum_scale=min(args.coordination_minimum_speed_scale, 0.20),
                )
                cumulative_schedule = schedule_document
                schedule_path = save_predictive_schedules(schedule_document, output_dir)
                events = correction_document.get("events", [])
                print(
                    f"coordination_pass: {pass_index + 1}/{max_passes}, "
                    f"predicted_events={len(events)}, schedule={schedule_path}"
                )
                if not events:
                    break
                affected = {
                    agent_id
                    for agent_id, record in correction_document["agents"].items()
                    if float(record.get("minimum_scale", 1.0)) < 0.999
                }
                for index, agent in enumerate(agents):
                    agent_id = str(agent.get("id", index))
                    if agent_id not in affected:
                        continue
                    _run_agent(
                        args=args,
                        paths=paths,
                        output_dir=output_dir,
                        repo=repo,
                        agent_id=agent_id,
                        agent_index=index,
                        force_root_lock=False,
                        post_idle_seconds=(
                            max(0.0, scene_end_time - effective_arrivals[agent_id])
                            if args.sync_terminal_idle_to_scene_end
                            else max(float(args.post_idle_seconds), 0.0)
                        ),
                        start_delay_seconds=0.0,
                        tempo_gain=tempo_gains.get(agent_id, 1.0),
                        navigation_schedule=schedule_path,
                    )
                if args.multi_agent_safety != "off":
                    pass_report = analyze_multi_agent_safety(
                        paths,
                        output_dir,
                        safety_extra_clearance=args.safety_extra_clearance,
                        minimum_body_radius=args.g1_minimum_radius_meters,
                    )
                    pass_report_path = save_safety_report(
                        pass_report,
                        output_dir,
                        suffix=f"coordination_pass_{pass_index + 1}",
                    )
                    print(f"coordination_safety_report: {pass_report_path}")
                    print(
                        "coordination_dynamic_collision_free: "
                        f"{pass_report['dynamic_collision_free']}"
                    )
                    if pass_report["dynamic_collision_free"]:
                        break

    if args.multi_agent_safety != "off":
        report = analyze_multi_agent_safety(
            paths,
            output_dir,
            safety_extra_clearance=args.safety_extra_clearance,
            minimum_body_radius=args.g1_minimum_radius_meters,
        )
        post_coordination_report_path = save_safety_report(report, output_dir, suffix="post_coordination")
        print(f"multi_agent_safety_post_coordination_report: {post_coordination_report_path}")
        print(f"multi_agent_safety_collision_free_post_coordination: {report['collision_free']}")
        print(f"multi_agent_safety_risky_agents_post_coordination: {report['risky_agents']}")
        if args.multi_agent_safety == "auto-root-lock" and report["risky_agents"] and not args.root_lock_to_planned_path:
            id_to_index = {str(agent.get("id", index)): index for index, agent in enumerate(agents)}
            max_passes = max(0, int(args.safety_max_rerun_passes))
            for pass_index in range(max_passes):
                root_lock_status = report.get("root_lock_status", {})
                rerun_agents = [
                    agent_id
                    for agent_id in report["risky_agents"]
                    if not bool(root_lock_status.get(agent_id, False))
                ]
                if not rerun_agents:
                    print(
                        "multi_agent_safety_rerun_stopped: "
                        "all currently risky agents already use root-lock tracking"
                    )
                    break
                print(
                    f"multi_agent_safety_rerun_pass: {pass_index + 1}/{max_passes}, "
                    f"agents={rerun_agents}"
                )
                for agent_id in rerun_agents:
                    _run_agent(
                        args=args,
                        paths=paths,
                        output_dir=output_dir,
                        repo=repo,
                        agent_id=agent_id,
                        agent_index=id_to_index[agent_id],
                        force_root_lock=True,
                        post_idle_seconds=(
                            max(0.0, scene_end_time - effective_arrivals[agent_id])
                            if args.sync_terminal_idle_to_scene_end
                            else max(float(args.post_idle_seconds), 0.0)
                        ),
                        start_delay_seconds=delays.get(agent_id, 0.0),
                        tempo_gain=tempo_gains.get(agent_id, 1.0),
                        navigation_schedule=None,
                    )
                report = analyze_multi_agent_safety(
                    paths,
                    output_dir,
                    safety_extra_clearance=args.safety_extra_clearance,
                    minimum_body_radius=args.g1_minimum_radius_meters,
                )
                pass_report = save_safety_report(report, output_dir, suffix=f"pass_{pass_index + 1}")
                print(f"multi_agent_safety_pass_report: {pass_report}")
                print(f"multi_agent_safety_collision_free_pass_{pass_index + 1}: {report['collision_free']}")
                print(f"multi_agent_safety_risky_agents_pass_{pass_index + 1}: {report['risky_agents']}")
                if report["collision_free"]:
                    break
        final_report_path = save_safety_report(report, output_dir)
        print(f"multi_agent_safety_report: {final_report_path}")
        print(f"multi_agent_safety_collision_free: {report['collision_free']}")
        print(f"multi_agent_safety_risky_agents: {report['risky_agents']}")
        if report["minimum_clearance_margin"] is not None:
            print(f"multi_agent_safety_minimum_clearance_margin: {report['minimum_clearance_margin']:.4f} m")
        if args.fail_on_unsafe and not report["collision_free"]:
            raise RuntimeError(
                "Final MotionBricks root trajectories are not safety-valid; "
                f"see {final_report_path}"
            )

    print(f"multi_agent_output_dir: {output_dir}")
    print("motionbricks_multi_agent_inference_ok: True")


if __name__ == "__main__":
    main()
