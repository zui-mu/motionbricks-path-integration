"""Drive NVIDIA MotionBricks full inference from a path-planner JSON file.

The official MotionBricks source and checkpoints are imported unchanged. This
adapter replaces the keyboard controller with deterministic path controls and
saves the model-generated G1 animation in an interchange-friendly NPZ file.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from motionbricks_path_adapter import PathTrajectory, load_path_trajectory, unit_direction
from navigation_safety import NavigationIntent, PredictiveSafetyFilter, StaticSafetyMap
from navigation_schedule import NavigationSchedule
from planner_control_bridge import ClosedLoopPathController


FPS = 30
CONTROL_FRAMES = 8
DEFAULT_REPO = os.environ.get("MOTIONBRICKS_REPO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a G1 animation with the official full MotionBricks model chain."
    )
    parser.add_argument("--paths", required=True, help="Path planner paths.json file")
    parser.add_argument("--agent", default="0", help="Agent id (for example A) or zero-based index")
    parser.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=(
            "GR00T-WholeBodyControl repository. If omitted, MOTIONBRICKS_REPO "
            "must be set in the environment."
        ),
    )
    parser.add_argument("--output", default="motionbricks_path_output.npz", help="Output NPZ path")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument(
        "--navigation-schedule",
        default=None,
        help="Optional predictive multi-agent speed schedule JSON.",
    )
    parser.add_argument("--path-scale", type=float, default=1.0, help="Planner units to meters")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional short validation run")
    parser.add_argument(
        "--max-arrival-extension-seconds",
        type=float,
        default=8.0,
        help=(
            "Maximum extra generation time when the actual MotionBricks root has "
            "not reached the goal by the planner-derived scene end."
        ),
    )
    parser.add_argument(
        "--post-idle-seconds",
        type=float,
        default=3.0,
        help="Official idle transition after path arrival (default: 3 seconds)",
    )
    parser.add_argument(
        "--terminal-idle-strategy",
        choices=["official_idle_postprocess", "zero_velocity_walk"],
        default="official_idle_postprocess",
        help=(
            "How to generate frames after reaching the final path target. "
            "official_idle_postprocess uses the official idle token and optional anchoring/freeze/sway. "
            "zero_velocity_walk keeps the recursive MotionBricks control in slow-walk mode with target_vel=0 "
            "and a fixed target, so walk-to-stand is generated as one softer continuous process."
        ),
    )
    parser.add_argument(
        "--terminal-idle-lock-facing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For zero_velocity_walk terminal idle, keep facing/movement direction fixed "
            "at the last locomotion heading so the character does not rotate in place."
        ),
    )
    parser.add_argument(
        "--terminal-idle-lock-position",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For zero_velocity_walk terminal idle, keep the specific target fixed "
            "at the actual root position from the first terminal wait frame so the "
            "character stands where the final generated step lands instead of sliding."
        ),
    )
    parser.add_argument(
        "--terminal-idle-root-brake",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For zero_velocity_walk terminal idle, apply a smooth export-time XY offset "
            "that cancels residual generated root drift after the landing frame."
        ),
    )
    parser.add_argument(
        "--terminal-idle-hold",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After arrival, keep the root anchored during official idle so the "
            "character can idle in place instead of drifting away."
        ),
    )
    parser.add_argument(
        "--terminal-idle-anchor",
        choices=["generated", "goal"],
        default="generated",
        help=(
            "'generated' anchors idle at the first generated idle root position "
            "to avoid popping; 'goal' anchors it at the final planner goal."
        ),
    )
    parser.add_argument(
        "--terminal-idle-hold-blend-frames",
        type=int,
        default=24,
        help="Number of frames used to blend into the terminal idle root hold",
    )
    parser.add_argument(
        "--terminal-idle-stabilize-delay-seconds",
        type=float,
        default=0.60,
        help=(
            "Delay root anchoring, lower-body freeze, and upper-body sway after "
            "idle starts so the official model can finish the last stopping step."
        ),
    )
    parser.add_argument(
        "--terminal-idle-freeze-lower-body",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "During terminal idle, freeze selected lower-body joints while leaving "
            "the rest of the body free to keep subtle official idle motion without foot sliding."
        ),
    )
    parser.add_argument(
        "--terminal-idle-freeze-mode",
        choices=["feet_only", "legs_no_pelvis", "full_lower"],
        default="legs_no_pelvis",
        help=(
            "Which lower-body joints to freeze during terminal idle. "
            "feet_only is the smoothest default and mainly prevents visible foot sliding; "
            "full_lower is stricter but can look stiffer at the walk-to-idle transition."
        ),
    )
    parser.add_argument(
        "--terminal-idle-upper-sway",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add a gentle deterministic upper-body idle sway after arrival so "
            "early-arriving agents keep visibly idling until the scene ends. "
            "Disabled by default because the smoother MotionBricks-preserving idle "
            "is more general and less likely to look procedural."
        ),
    )
    parser.add_argument(
        "--terminal-idle-upper-sway-amplitude",
        type=float,
        default=0.050,
        help="Meters of upper-body idle sway at the hands; shoulders/waist use smaller weights.",
    )
    parser.add_argument(
        "--terminal-idle-upper-sway-frequency",
        type=float,
        default=0.18,
        help="Cycles per second for terminal upper-body idle sway.",
    )
    parser.add_argument(
        "--terminal-idle-smooth-upper-body",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "After terminal stabilization, smooth MotionBricks' generated upper-body "
            "motion instead of adding a procedural sway. This keeps subtle generated "
            "motion while reducing visible jitter."
        ),
    )
    parser.add_argument(
        "--terminal-idle-upper-smooth-alpha",
        type=float,
        default=0.16,
        help=(
            "Exponential smoothing factor for terminal upper-body motion. "
            "Smaller is steadier; larger preserves more MotionBricks detail."
        ),
    )
    parser.add_argument(
        "--terminal-idle-upper-motion-scale",
        type=float,
        default=1.45,
        help=(
            "Scale the smoothed terminal upper-body motion around the stabilized pose. "
            "Values above 1.0 make MotionBricks' own subtle idle movement more visible."
        ),
    )
    parser.add_argument(
        "--lookahead-seconds",
        type=float,
        default=1.5,
        help="Path target lookahead used by the official spring controller (default: 1.5 seconds)",
    )
    parser.add_argument("--position-gain", type=float, default=0.45, help="Path tracking correction strength")
    parser.add_argument(
        "--open-loop-time-control",
        action="store_true",
        help="Use the older time-indexed controller instead of actual-root closed-loop path control",
    )
    parser.add_argument(
        "--min-lookahead-meters",
        type=float,
        default=0.35,
        help="Closed-loop controller minimum local target distance",
    )
    parser.add_argument(
        "--max-lookahead-meters",
        type=float,
        default=1.50,
        help="Closed-loop controller maximum local target distance",
    )
    parser.add_argument(
        "--max-position-gain",
        type=float,
        default=1.25,
        help="Closed-loop controller maximum lateral correction strength",
    )
    parser.add_argument(
        "--arrival-tolerance-meters",
        type=float,
        default=0.20,
        help="Closed-loop controller distance considered arrived at the final path point",
    )
    parser.add_argument(
        "--segment-length",
        type=float,
        default=0.0,
        help="Split planner paths into local MotionBricks targets of about this length in meters; default 0 disables hard segments",
    )
    parser.add_argument(
        "--turn-split-degrees",
        type=float,
        default=35.0,
        help="Also split path segments at turns sharper than this angle",
    )
    parser.add_argument(
        "--root-lock-to-planned-path",
        action="store_true",
        help=(
            "Post-process the generated root translation onto the planner path while keeping "
            "MotionBricks-generated local body motion. This is useful when collision safety "
            "requires strict path execution."
        ),
    )
    parser.add_argument(
        "--foot-planting",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply a lightweight export-time foot planting correction. This does not change "
            "the official MotionBricks model output or solve leg IK; it only adds a small, "
            "smooth XY correction to low foot joints while they appear planted, reducing visible foot sliding."
        ),
    )
    parser.add_argument(
        "--foot-planting-height-margin",
        type=float,
        default=0.030,
        help="Meters above each foot's low height percentile still considered near-ground contact.",
    )
    parser.add_argument(
        "--foot-planting-min-contact-frames",
        type=int,
        default=4,
        help="Minimum consecutive near-ground frames before a foot contact is locked.",
    )
    parser.add_argument(
        "--foot-planting-smoothing-alpha",
        type=float,
        default=0.40,
        help="Per-frame smoothing factor for lightweight foot joint planting offsets.",
    )
    parser.add_argument(
        "--foot-planting-max-offset",
        type=float,
        default=0.05,
        help="Maximum XY correction in meters for planted foot joints.",
    )
    parser.add_argument("--slow-walk-threshold", type=float, default=0.55)
    parser.add_argument("--idle-speed-threshold", type=float, default=0.05)
    parser.add_argument(
        "--initial-facing",
        choices=["path", "clip"],
        default="path",
        help=(
            "Initial root heading. 'path' rotates the initial official idle context "
            "to the first route tangent before frame 0, avoiding a visible in-place "
            "turn. 'clip' preserves the checkpoint clip heading for comparisons."
        ),
    )
    parser.add_argument(
        "--static-safety",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter navigation controls against static_map exported in paths.json.",
    )
    parser.add_argument(
        "--g1-minimum-radius-meters",
        type=float,
        default=0.25,
        help="Minimum root-disc radius used for G1 navigation safety.",
    )
    parser.add_argument(
        "--static-safety-extra-clearance-meters",
        type=float,
        default=0.0,
        help=(
            "Hard map-edge clearance beyond the effective G1 radius. The "
            "planner's clearance is a preferred planning buffer, not a second "
            "hard collision radius during generated-root recovery."
        ),
    )
    parser.add_argument(
        "--static-safety-horizon-seconds",
        type=float,
        default=0.90,
        help="Short horizon used to reject controls that leave the walkable corridor.",
    )
    parser.add_argument(
        "--static-safety-response-seconds",
        type=float,
        default=0.35,
        help="Estimated MotionBricks root response time used by static trajectory prediction.",
    )
    parser.add_argument(
        "--control-position-smoothing-seconds",
        type=float,
        default=0.45,
        help="Smooth the full planner path before deriving MotionBricks control targets",
    )
    parser.add_argument(
        "--control-speed-smoothing-seconds",
        type=float,
        default=0.60,
        help="Smooth target_vel over the full planner path before inference",
    )
    parser.add_argument(
        "--safety-aware-smoothing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Preserve high-curvature planner turns while smoothing the control path. "
            "This keeps MotionBricks natural on straight sections without cutting "
            "dangerous corners as aggressively."
        ),
    )
    parser.add_argument(
        "--control-max-smoothing-deviation-meters",
        type=float,
        default=0.14,
        help="Maximum XY distance the smoothed control path may deviate from the original planner path.",
    )
    parser.add_argument(
        "--control-turn-preserve-degrees",
        type=float,
        default=18.0,
        help="Raw path turn angle where safety-aware smoothing begins preserving the original corner.",
    )
    parser.add_argument(
        "--control-turn-preserve-radius-meters",
        type=float,
        default=0.85,
        help="Arc-length radius around turns where safety-aware smoothing is weakened.",
    )
    parser.add_argument(
        "--motion-time-scale",
        type=float,
        default=1.0,
        help=(
            "Uniformly scale the planner clock before feeding MotionBricks. "
            "Values above 1.0 preserve the same path and multi-agent relative "
            "timing but ask MotionBricks to walk slower, which is often more "
            "natural than forcing a fast planner speed."
        ),
    )
    parser.add_argument(
        "--start-delay-seconds",
        type=float,
        default=0.0,
        help=(
            "Traffic-control delay budget. With the default soft mode this "
            "means moving slowly for this many seconds, not freezing in place."
        ),
    )
    parser.add_argument(
        "--start-delay-mode",
        choices=["soft", "hard"],
        default="soft",
        help=(
            "soft: slow the early path clock and target velocity; hard: hold "
            "at the start. soft is preferred for natural MotionBricks output."
        ),
    )
    parser.add_argument(
        "--start-delay-soft-factor",
        type=float,
        default=0.25,
        help="Speed/progress multiplier during soft start-delay yielding.",
    )
    parser.add_argument(
        "--start-prep-seconds",
        type=float,
        default=0.85,
        help=(
            "Before a delayed agent starts moving, keep MotionBricks in a "
            "zero-speed locomotion chain and smoothly blend the facing target "
            "toward the walking direction. This avoids an idle-to-walk snap."
        ),
    )
    parser.add_argument(
        "--start-prep-min-speed",
        type=float,
        default=0.34,
        help=(
            "Minimum target speed used during the final start-prep ramp. "
            "Very tiny slow-walk speeds can make MotionBricks produce sideways "
            "or oversized steps, so the prep ramp enters locomotion only after "
            "a controllable low walking speed is available."
        ),
    )
    parser.add_argument(
        "--start-prep-target-horizon-seconds",
        type=float,
        default=0.65,
        help=(
            "Short future horizon used for specific_target_positions during "
            "start prep. Keeping the target window near the character avoids "
            "the model chasing a far path point while still mostly waiting."
        ),
    )
    parser.add_argument(
        "--continuous-official-idle",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Regenerate MotionBricks' official idle during a long departure wait "
            "before its finite clip buffer reaches the repeated final frame."
        ),
    )
    parser.add_argument(
        "--speed-schedule-correction",
        type=float,
        default=0.0,
        help=(
            "Small input-side target_vel correction based on planner-time minus "
            "actual-root path progress time. 0 disables it."
        ),
    )
    parser.add_argument("--speed-schedule-min-factor", type=float, default=0.75)
    parser.add_argument("--speed-schedule-max-factor", type=float, default=1.25)
    parser.add_argument(
        "--tempo-match-gain",
        type=float,
        default=1.0,
        help=(
            "Multiply the final MotionBricks target speed by this factor. "
            "Values above 1.0 make the walk a bit faster while preserving the same "
            "path-shaping logic."
        ),
    )
    parser.add_argument(
        "--turn-slowdown-degrees",
        type=float,
        default=18.0,
        help="Apply gradual speed reduction when the smoothed path turns faster than this per-frame angle",
    )
    parser.add_argument(
        "--turn-slowdown-min-factor",
        type=float,
        default=0.65,
        help="Minimum speed multiplier applied by turn slowdown",
    )
    parser.add_argument(
        "--path-constraints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use curvature-derived soft keypoints from the smoothed path as "
            "MotionBricks specific targets. This keeps generation continuous "
            "while helping turns follow the planner path."
        ),
    )
    parser.add_argument(
        "--constraint-turn-degrees",
        type=float,
        default=22.0,
        help="Minimum smoothed-path heading change used to create a soft keypoint",
    )
    parser.add_argument(
        "--constraint-min-spacing-meters",
        type=float,
        default=0.70,
        help="Minimum arc-length spacing between curvature keypoints",
    )
    parser.add_argument(
        "--constraint-capture-radius-meters",
        type=float,
        default=0.28,
        help="Distance at which a generated root is considered to have reached a keypoint",
    )
    parser.add_argument(
        "--constraint-lookahead-meters",
        type=float,
        default=2.20,
        help="Only use a curvature keypoint as the specific target when it is within this arc distance",
    )
    parser.add_argument(
        "--constraint-slowdown-radius-meters",
        type=float,
        default=0.85,
        help=(
            "Distance where optional curvature-keypoint slowdown starts. "
            "No slowdown is applied when constraint-speed-factor is 1.0."
        ),
    )
    parser.add_argument(
        "--constraint-speed-factor",
        type=float,
        default=1.0,
        help=(
            "Minimum speed multiplier near a curvature keypoint. "
            "Default 1.0 keeps keypoints as targets only, without pausing/slowing."
        ),
    )
    parser.add_argument(
        "--constraint-target-blend",
        type=float,
        default=0.72,
        help=(
            "Blend between ordinary forward lookahead (0) and the active bend "
            "constraint (1). Values below 1 avoid staring at a sharp point."
        ),
    )
    parser.add_argument(
        "--startup-ramp-seconds",
        type=float,
        default=0.45,
        help=(
            "Smoothly ramp target speed from a low initial factor to the planned "
            "speed during the first few seconds of motion."
        ),
    )
    parser.add_argument(
        "--startup-min-speed-factor",
        type=float,
        default=0.25,
        help=(
            "Initial multiplier used at the very beginning of motion. "
            "Lower values make the launch gentler but slower."
        ),
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-specific-target", action="store_true", help="Use only direction and speed controls")
    parser.add_argument(
        "--specific-target-mode",
        choices=["point", "trajectory"],
        default="trajectory",
        help=(
            "How to fill MotionBricks specific_target_positions. "
            "'point' repeats one lookahead point for all target frames. "
            "'trajectory' samples the path at the future target frames so the "
            "official model receives a moving short-horizon target instead of "
            "a zero-velocity future point."
        ),
    )
    parser.add_argument(
        "--specific-target-future-seconds",
        type=float,
        default=1.0,
        help=(
            "Future offset used for trajectory specific targets. MotionBricks' "
            "target window represents roughly one second ahead, so the default "
            "matches the official spring-model target timing."
        ),
    )
    parser.add_argument(
        "--specific-target-schedule-blend",
        type=float,
        default=0.35,
        help=(
            "Blend factor for the time used to sample trajectory specific targets. "
            "0.0 follows only the generated root's actual path progress; 1.0 "
            "uses the planner's original clock. A small value keeps MotionBricks "
            "natural while reducing speed/timing drift from the planned path."
        ),
    )
    return parser.parse_args()


def _resolve_agent_selector(value: str) -> str | int:
    return int(value) if value.isdigit() else value


def _load_agent_navigation_profile(
    paths_file: Path,
    selector: str | int,
    *,
    minimum_radius: float,
) -> tuple[str, float, float]:
    """Return agent id, effective radius, and planner clearance."""

    with paths_file.open("r", encoding="utf-8-sig") as handle:
        document = json.load(handle)
    agents = document.get("agents") if isinstance(document, dict) else None
    if not isinstance(agents, list) or not agents:
        raise ValueError("paths JSON must contain a non-empty agents array")
    if isinstance(selector, int):
        if selector < 0 or selector >= len(agents):
            raise IndexError(f"agent index {selector} is outside 0..{len(agents) - 1}")
        record = agents[selector]
    else:
        record = next(
            (item for index, item in enumerate(agents) if str(item.get("id", index)) == str(selector)),
            None,
        )
        if record is None:
            raise KeyError(f"agent id not found: {selector}")
    agent_id = str(record.get("id", selector))
    planner_radius = float(record.get("planning_radius", record.get("radius", 0.25)))
    effective_radius = max(planner_radius, max(float(minimum_radius), 0.05))
    planner_clearance = max(float(document.get("clearance", 0.0)), 0.0)
    return agent_id, effective_radius, planner_clearance


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _load_official_agent(repo: Path, device: str):
    motionbricks_dir = repo / "motionbricks"
    result_dir = motionbricks_dir / "out"
    data_root = motionbricks_dir / "datasets"
    clips_ckpt = result_dir / "G1-clip.ckpt"
    skeleton_xml = motionbricks_dir / "assets" / "skeletons" / "g1" / "g1.xml"

    _require_file(clips_ckpt, "official G1 clip checkpoint")
    _require_file(skeleton_xml, "official G1 skeleton XML")
    for model_name in ("motionbricks_pose", "motionbricks_root", "motionbricks_vqvae"):
        _require_file(
            result_dir / model_name / "version_1" / "checkpoints" / "model-step=2000000.ckpt",
            f"official {model_name} checkpoint",
        )

    # Official configs contain paths relative to the motionbricks subproject.
    os.chdir(motionbricks_dir)
    sys.path.insert(0, str(motionbricks_dir))

    from motionbricks.exp_setup.experiment import test
    from motionbricks.motion_backbone.demo.full_agent import full_navigation_agent
    from motionbricks.motion_backbone.inference.motion_inference import motion_inference

    test_args = SimpleNamespace(
        result_dir=str(result_dir),
        data_root=str(data_root),
        explicit_dataset_folder=None,
        EXP=None,
        return_model_configs=True,
        return_dataloader=False,
    )
    models, confs = test(test_args)
    checkpoint_paths: dict[str, str] = {}
    for model_name in ("pose", "root"):
        checkpoint_path = Path(confs[model_name].ckpt_path).resolve()
        checkpoint = torch.load(checkpoint_path, map_location=device)
        models[model_name].load_state_dict(checkpoint["state_dict"])
        models[model_name].eval()
        checkpoint_paths[model_name] = str(checkpoint_path)

    inferencer = motion_inference(models, models["pose"].args, device=device).eval()
    agent = full_navigation_agent(
        inferencer,
        train_dataloader=None,
        device=device,
        speed_scale=[1.0, 1.0],
        target_root_realignment=True,
        source_root_realignment=True,
        force_canonicalization=True,
        skeleton_xml=str(skeleton_xml),
        skip_ending_target_cond=False,
        filter_qpos=True,
        clips="G1",
        ckpt_path=str(clips_ckpt),
        reprocess_clips=False,
    ).to(device)
    checkpoint_paths["vqvae"] = str(
        (result_dir / "motionbricks_vqvae" / "version_1" / "checkpoints" / "model-step=2000000.ckpt").resolve()
    )
    checkpoint_paths["clips"] = str(clips_ckpt.resolve())
    return agent, checkpoint_paths, motionbricks_dir


def _mode_and_tokens(
    agent,
    speed: float,
    idle_threshold: float,
    slow_threshold: float,
    *,
    force_name: str | None = None,
):
    clip_names = list(agent._clip_holder.CLIPS.keys())
    if force_name is not None:
        name = force_name
    elif speed <= idle_threshold:
        name = "idle"
    elif speed <= slow_threshold:
        name = "slow_walk"
    else:
        name = "walk"
    mode_id = clip_names.index(name)
    allowed = agent._clip_holder.CLIPS[name].get("allowed_pred_num_tokens")
    allowed_tensor = torch.tensor(allowed, dtype=torch.int32).view(1, -1) if allowed is not None else None
    return name, mode_id, allowed_tensor


def _planner_xy_to_mujoco_xyz(xy: np.ndarray) -> np.ndarray:
    # Both the source planner and MuJoCo use a right-handed Z-up XY ground plane.
    return np.asarray([xy[0], xy[1], 0.0], dtype=np.float32)


def _heading_from_xy(direction: np.ndarray, fallback: np.ndarray) -> float:
    vector = unit_direction(
        np.asarray(direction, dtype=np.float32),
        np.asarray(fallback, dtype=np.float32),
    )
    return math.atan2(float(vector[1]), float(vector[0]))


def _qpos_heading_xy(qpos: np.ndarray, fallback_xy: np.ndarray | None = None) -> np.ndarray:
    """Extract the current MuJoCo free-root yaw direction from qpos.

    MotionBricks qpos follows MuJoCo free-joint layout:
    ``x, y, z, qw, qx, qy, qz, ...``.  During start delays we should preserve
    this current heading instead of telling the official spring model to face
    the future walking direction, otherwise the character can visibly rotate
    in place before its walking gait starts.
    """
    qpos = np.asarray(qpos, dtype=np.float32)
    if qpos.shape[0] < 7:
        return unit_direction(
            np.asarray([1.0, 0.0], dtype=np.float32),
            fallback_xy,
        ).astype(np.float32)
    qw, qx, qy, qz = [float(value) for value in qpos[3:7]]
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return unit_direction(
        np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float32),
        fallback_xy,
    ).astype(np.float32)


def _first_route_direction(trajectory: PathTrajectory) -> np.ndarray:
    """Return the first stable non-zero route tangent in planner XY."""

    positions = np.asarray(trajectory.positions_xy, dtype=np.float64)
    for index in range(1, len(positions)):
        delta = positions[index] - positions[0]
        if float(np.linalg.norm(delta)) >= 0.05:
            return unit_direction(delta, np.asarray([1.0, 0.0], dtype=np.float32)).astype(np.float32)
    for velocity in np.asarray(trajectory.velocities_xy, dtype=np.float64):
        if float(np.linalg.norm(velocity)) > 1e-5:
            return unit_direction(velocity, np.asarray([1.0, 0.0], dtype=np.float32)).astype(np.float32)
    return np.asarray([1.0, 0.0], dtype=np.float32)


def _quaternion_multiply_wxyz(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Hamilton product for tensors whose final axis is ``(w, x, y, z)``."""

    aw, ax, ay, az = first.unbind(dim=-1)
    bw, bx, by, bz = second.unbind(dim=-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _align_initial_agent_heading(agent, target_direction_xy: np.ndarray) -> float:
    """Rotate the initial official idle buffer before any frame is exported.

    The route planner does not currently specify a semantic starting heading.
    Aligning the initial context to the route tangent prevents the controller
    from spending the first walking frames turning in place.  Joint angles and
    the official idle clip remain unchanged; only the free-root world transform
    is rotated as a rigid body.
    """

    qpos = agent.frames.get("mujoco_qpos")
    if qpos is None or qpos.ndim != 3 or qpos.shape[-1] < 7:
        return 0.0
    target = unit_direction(
        np.asarray(target_direction_xy, dtype=np.float32),
        np.asarray([1.0, 0.0], dtype=np.float32),
    )
    first = qpos[0, 0].detach().cpu().numpy()
    current = _qpos_heading_xy(first, np.asarray([1.0, 0.0], dtype=np.float32))
    target_yaw = math.atan2(float(target[1]), float(target[0]))
    current_yaw = math.atan2(float(current[1]), float(current[0]))
    delta = math.atan2(math.sin(target_yaw - current_yaw), math.cos(target_yaw - current_yaw))
    if abs(delta) <= 1e-6:
        return 0.0

    cosine = math.cos(delta)
    sine = math.sin(delta)
    rotation_xy = torch.tensor(
        [[cosine, -sine], [sine, cosine]],
        dtype=qpos.dtype,
        device=qpos.device,
    )
    anchor = qpos[:, :1, :2].clone()
    relative = qpos[:, :, :2] - anchor
    qpos[:, :, :2] = torch.matmul(relative, rotation_xy.transpose(0, 1)) + anchor

    half = delta * 0.5
    yaw_quaternion = torch.tensor(
        [math.cos(half), 0.0, 0.0, math.sin(half)],
        dtype=qpos.dtype,
        device=qpos.device,
    ).view(1, 1, 4)
    qpos[:, :, 3:7] = _quaternion_multiply_wxyz(
        yaw_quaternion.expand(qpos.shape[0], qpos.shape[1], 4),
        qpos[:, :, 3:7],
    )
    return math.degrees(delta)


def _delayed_control_time(
    sim_time: float,
    *,
    start_delay_seconds: float,
    mode: str,
    soft_factor: float,
) -> float:
    """Map scene time to planner time after a full departure reservation.

    The visible root is held by model-native idle controls before departure,
    so advancing the route clock during that hold would silently skip the
    beginning of the path and create a sideways catch-up step. ``soft`` now
    refers only to the final model-native preparation ramp.
    """
    sim_time = max(float(sim_time), 0.0)
    delay = max(float(start_delay_seconds), 0.0)
    if delay <= 0.0:
        return sim_time
    return max(0.0, sim_time - delay)


def _future_specific_targets(
    *,
    trajectory: PathTrajectory,
    progress_time: float,
    sim_time: float,
    fallback_target_xy: np.ndarray,
    fallback_facing_xy: np.ndarray,
    num_frames: int,
    fps: int,
    path_scale: float,
    future_seconds: float,
    time_scale: float,
    schedule_blend: float,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Build MotionBricks' future target window from the planner path.

    The official agent treats ``specific_target_positions`` as the target root
    positions for the future target frames.  Repeating one point makes the
    target window have zero velocity, which can make the model hesitate or
    plant/slip near starts and turns.  The trajectory mode instead samples a
    tiny future path segment so the target window carries both position and
    velocity information.
    """
    fallback_target_xy = np.asarray(fallback_target_xy, dtype=np.float32).reshape(2)
    fallback_facing_xy = np.asarray(fallback_facing_xy, dtype=np.float32).reshape(2)
    if mode == "point" or num_frames <= 1:
        positions_xy = np.repeat(fallback_target_xy[None, :], num_frames, axis=0).astype(np.float32)
        heading = _heading_from_xy(fallback_facing_xy, np.asarray([1.0, 0.0], dtype=np.float32))
        headings = np.full(num_frames, heading, dtype=np.float32)
        return positions_xy, headings, "point"

    schedule_blend = float(np.clip(schedule_blend, 0.0, 1.0))
    planner_time = min(max(float(sim_time), float(trajectory.times[0])), float(trajectory.arrival_time))
    actual_progress_time = min(max(float(progress_time), float(trajectory.times[0])), float(trajectory.arrival_time))
    reference_time = (
        actual_progress_time * (1.0 - schedule_blend)
        + planner_time * schedule_blend
    )
    time_scale = float(np.clip(time_scale, 0.02, 2.0))
    start_time = float(reference_time) + max(float(future_seconds), 0.0) * time_scale
    times = start_time + np.arange(num_frames, dtype=np.float32) / float(fps) * time_scale
    times = np.clip(times, float(trajectory.times[0]), float(trajectory.arrival_time))
    sampled = trajectory.sample(times, path_scale=path_scale)
    positions_xy = sampled["positions_xy"].astype(np.float32)
    velocities_xy = sampled["velocities_xy"].astype(np.float32)

    # If the future window is clipped at the end of the route, the sampled
    # velocities can go to zero.  Keep the final heading from the controller so
    # terminal zero-speed controls still face the intended direction.
    headings: list[float] = []
    last_direction = unit_direction(fallback_facing_xy, np.asarray([1.0, 0.0], dtype=np.float32))
    for index in range(num_frames):
        if index + 1 < num_frames:
            candidate = positions_xy[index + 1] - positions_xy[index]
        else:
            candidate = velocities_xy[index]
        last_direction = unit_direction(candidate, last_direction).astype(np.float32)
        headings.append(math.atan2(float(last_direction[1]), float(last_direction[0])))
    return positions_xy, np.asarray(headings, dtype=np.float32), "trajectory"


def _make_control(
    agent,
    trajectory: PathTrajectory,
    segment_breakpoints: np.ndarray | None,
    closed_loop_controller: ClosedLoopPathController | None,
    sim_time: float,
    current_qpos: np.ndarray,
    current_root_velocity_xy: np.ndarray,
    args: argparse.Namespace,
    device: str,
    safety_filter: PredictiveSafetyFilter | None = None,
    safety_agent_id: str | None = None,
    safety_body_radius: float = 0.25,
    navigation_speed_scale: float = 1.0,
    command_latency_seconds: float = 0.0,
):
    current_xy = np.asarray(current_qpos[:2], dtype=np.float32)
    if closed_loop_controller is not None:
        local_plan = closed_loop_controller.plan(
            current_xy,
            sim_time,
            post_idle_seconds=args.post_idle_seconds,
            actual_speed_mps=float(np.linalg.norm(current_root_velocity_xy)),
            actual_velocity_xy=current_root_velocity_xy,
            command_latency_seconds=command_latency_seconds,
        )
        desired_xy = local_plan.desired_position
        target_xy = local_plan.target_position
        desired_velocity = local_plan.desired_velocity
        desired_speed = local_plan.desired_speed
        movement_direction = local_plan.movement_direction
        facing_direction = local_plan.facing_direction
        active_segment = local_plan.nearest_index
        segment_end_time = local_plan.progress_time
        control_state = local_plan.state
        cross_track_error = local_plan.cross_track_error
        curvature_degrees = local_plan.curvature_degrees
        constraint_index = local_plan.constraint_index
        constraint_position = local_plan.constraint_position
        constraint_distance = local_plan.constraint_distance
        schedule_error_seconds = local_plan.schedule_error_seconds
        speed_schedule_factor = local_plan.speed_schedule_factor
        arrived = local_plan.arrived
    else:
        active_segment = -1
        segment_end_time = trajectory.arrival_time
        if segment_breakpoints is not None:
            active_segment, segment_end_time = trajectory.segment_for_time(sim_time, segment_breakpoints)

        look_time = min(sim_time + args.lookahead_seconds, segment_end_time, trajectory.arrival_time)
        now = trajectory.sample([min(sim_time, trajectory.arrival_time)], path_scale=args.path_scale)
        future = trajectory.sample([look_time], path_scale=args.path_scale)
        desired_xy = now["positions_xy"][0]
        target_xy = future["positions_xy"][0]
        desired_velocity = now["velocities_xy"][0]
        desired_speed = float(now["speeds"][0])

        if sim_time >= trajectory.arrival_time:
            desired_speed = 0.0
            target_xy = trajectory.sample([trajectory.arrival_time], path_scale=args.path_scale)["positions_xy"][0]
        elif segment_breakpoints is not None:
            target_xy = trajectory.sample([segment_end_time], path_scale=args.path_scale)["positions_xy"][0]

        tracking_vector = target_xy - current_xy
        feedforward_direction = unit_direction(desired_velocity, target_xy - desired_xy)
        movement_direction = unit_direction(
            feedforward_direction + args.position_gain * tracking_vector,
            feedforward_direction,
        )
        facing_direction = unit_direction(desired_velocity, movement_direction)
        control_state = "OPEN_LOOP"
        cross_track_error = float(np.linalg.norm(current_xy - desired_xy))
        curvature_degrees = 0.0
        constraint_index = -1
        constraint_position = target_xy
        constraint_distance = float(np.linalg.norm(target_xy - current_xy))
        schedule_error_seconds = 0.0
        speed_schedule_factor = 1.0
        arrived = sim_time >= trajectory.arrival_time

    if (
        args.startup_ramp_seconds > 0.0
        and sim_time < args.startup_ramp_seconds
        and desired_speed > 0.0
    ):
        startup_phase = float(np.clip(sim_time / args.startup_ramp_seconds, 0.0, 1.0))
        startup_phase = startup_phase * startup_phase * (3.0 - 2.0 * startup_phase)
        startup_factor = args.startup_min_speed_factor + (1.0 - args.startup_min_speed_factor) * startup_phase
        desired_speed = float(desired_speed * startup_factor)
        desired_velocity = np.asarray(desired_velocity, dtype=np.float32) * float(startup_factor)
        movement_direction = unit_direction(desired_velocity, movement_direction).astype(np.float32)
        facing_direction = unit_direction(desired_velocity, facing_direction).astype(np.float32)
        if control_state not in {"IDLE", "ARRIVE"}:
            control_state = "STARTUP"

    tempo_match_gain = max(float(args.tempo_match_gain), 0.0)
    effective_desired_speed = float(desired_speed * tempo_match_gain)
    effective_desired_velocity = np.asarray(desired_velocity, dtype=np.float32) * float(tempo_match_gain)
    navigation_speed_scale = float(np.clip(navigation_speed_scale, 0.05, 1.25))
    effective_desired_speed *= navigation_speed_scale
    effective_desired_velocity *= navigation_speed_scale

    # A realtime controller should not ask a walking gait to make progress at
    # arbitrary crawl speeds. Keep a natural lower bound during locomotion;
    # the multi-agent supervisor can still turn the command into WAIT when a
    # conflict requires a slower response.
    minimum_gait_speed = max(float(getattr(args, "minimum_gait_speed_mps", 0.0)), 0.0)
    if (
        minimum_gait_speed > 0.0
        and effective_desired_speed > 0.0
        and control_state not in {"IDLE", "ARRIVE", "TERMINAL_SETTLE", "TERMINAL_SLOW", "DECELERATING"}
    ):
        effective_desired_speed = max(effective_desired_speed, minimum_gait_speed)

    static_safety_reason = "disabled"
    static_clearance_meters = None
    safety_heading_offset_degrees = 0.0
    safety_speed_scale = 1.0
    if safety_filter is not None and safety_agent_id is not None and effective_desired_speed > 0.0:
        path_scale = float(args.path_scale)
        if path_scale <= 0.0:
            raise ValueError("path_scale must be positive")
        world_origin = trajectory.origin_xy.astype(np.float32)
        current_world_xy = world_origin + current_xy / path_scale
        target_world_xy = current_world_xy + (np.asarray(target_xy, dtype=np.float32) - current_xy) / path_scale
        measured_world_velocity = np.asarray(current_root_velocity_xy, dtype=np.float32) / path_scale
        intent = NavigationIntent(
            agent_id=safety_agent_id,
            position_xy=current_world_xy,
            velocity_xy=measured_world_velocity,
            movement_direction=np.asarray(movement_direction, dtype=np.float32),
            facing_direction=np.asarray(facing_direction, dtype=np.float32),
            target_position=target_world_xy,
            target_speed=effective_desired_speed / path_scale,
            body_radius=float(safety_body_radius),
        )
        decision = safety_filter.filter(
            {safety_agent_id: intent},
            priority_order=[safety_agent_id],
        )[safety_agent_id]
        filtered = decision.intent
        effective_desired_speed = float(filtered.target_speed) * path_scale
        effective_desired_velocity = np.asarray(filtered.velocity_xy, dtype=np.float32) * path_scale
        movement_direction = np.asarray(filtered.movement_direction, dtype=np.float32)
        facing_direction = np.asarray(filtered.facing_direction, dtype=np.float32)
        target_xy = (
            current_xy
            + (np.asarray(filtered.target_position, dtype=np.float32) - current_world_xy) * path_scale
        ).astype(np.float32)
        static_safety_reason = decision.reason
        static_clearance_meters = decision.static_clearance_meters
        safety_heading_offset_degrees = float(decision.heading_offset_degrees)
        safety_speed_scale = float(decision.speed_scale)

    force_mode_name = None
    if (
        args.terminal_idle_strategy == "zero_velocity_walk"
        and control_state in {"IDLE", "ARRIVE"}
    ):
        # Treat terminal waiting as a zero-speed continuation of locomotion
        # instead of switching to a separate idle token immediately.  This
        # keeps the official recursive generator responsible for the soft
        # walk-to-stand transition and avoids an external animation splice.
        force_mode_name = "slow_walk"
        desired_speed = 0.0
        desired_velocity = np.zeros_like(desired_velocity, dtype=np.float32)
        effective_desired_speed = 0.0
        effective_desired_velocity = np.zeros_like(effective_desired_velocity, dtype=np.float32)
    mode_name, mode_id, allowed = _mode_and_tokens(
        agent,
        effective_desired_speed,
        args.idle_speed_threshold,
        args.slow_walk_threshold,
        force_name=force_mode_name,
    )
    movement_xyz = _planner_xy_to_mujoco_xyz(movement_direction)
    facing_xyz = _planner_xy_to_mujoco_xyz(facing_direction)
    control = {
        "movement_direction": torch.from_numpy(movement_xyz).view(1, 3),
        "facing_direction": torch.from_numpy(facing_xyz).view(1, 3),
        # torch.nn.functional.one_hot in the official agent requires int64 indices.
        "mode": torch.tensor([mode_id], dtype=torch.int64),
        "context_mujoco_qpos": agent.get_context_mujoco_qpos(),
    }
    if not bool(getattr(args, "omit_target_vel", False)):
        control["target_vel"] = torch.tensor(
            [max(effective_desired_speed, 0.0)], dtype=torch.float32
        )
    if not bool(getattr(args, "omit_random_seed", False)):
        control["random_seed"] = torch.tensor(
            [args.seed + int(round(sim_time * FPS))], dtype=torch.int64
        )
    if allowed is not None:
        control["allowed_pred_num_tokens"] = allowed

    if not args.no_specific_target:
        specific_positions_xy, specific_headings, specific_target_source = _future_specific_targets(
            trajectory=trajectory,
            progress_time=segment_end_time,
            sim_time=sim_time,
            fallback_target_xy=target_xy,
            fallback_facing_xy=facing_direction,
            num_frames=agent.NUM_FRAMES_PER_TOKEN,
            fps=FPS,
            path_scale=args.path_scale,
            future_seconds=args.specific_target_future_seconds,
            time_scale=(
                navigation_speed_scale
                * max(0.75, min(1.50, float(args.tempo_match_gain)))
            ),
            schedule_blend=args.specific_target_schedule_blend,
            mode=args.specific_target_mode,
        )
        if static_safety_reason not in {"nominal", "disabled"} and safety_filter is not None:
            # A safety intervention must not be contradicted by the nominal
            # future path window once the root is at the hard boundary. Normal
            # anticipatory corridor guidance keeps the original trajectory
            # window so MotionBricks sees a stable centreline rather than a new
            # artificial straight segment on every control update.
            safe_direction = unit_direction(movement_direction, facing_direction).astype(np.float32)
            target_times = (
                max(float(args.specific_target_future_seconds), 0.0)
                + np.arange(agent.NUM_FRAMES_PER_TOKEN, dtype=np.float32) / float(FPS)
            )
            specific_positions_xy = (
                current_xy[None, :]
                + safe_direction[None, :] * effective_desired_speed * target_times[:, None]
            ).astype(np.float32)
            safe_heading = math.atan2(float(safe_direction[1]), float(safe_direction[0]))
            specific_headings = np.full(agent.NUM_FRAMES_PER_TOKEN, safe_heading, dtype=np.float32)
            specific_target_source = "predictive_safety"
        specific_positions_xyz = np.stack(
            [_planner_xy_to_mujoco_xyz(xy) for xy in specific_positions_xy],
            axis=0,
        ).astype(np.float32)
        control["specific_target_positions"] = torch.from_numpy(
            specific_positions_xyz
        ).view(1, agent.NUM_FRAMES_PER_TOKEN, 3)
        control["specific_target_headings"] = torch.from_numpy(
            specific_headings.astype(np.float32)
        ).view(1, agent.NUM_FRAMES_PER_TOKEN)
        control["has_specific_target"] = torch.tensor([[True]], dtype=torch.int32)
    else:
        specific_target_source = "disabled"

    debug = {
        "mode": mode_name,
        "desired_position": desired_xy,
        "target_position": target_xy,
        "desired_speed": desired_speed,
        "effective_desired_speed": effective_desired_speed,
        "tempo_match_gain": tempo_match_gain,
        "navigation_speed_scale": navigation_speed_scale,
        "measured_root_velocity": np.asarray(current_root_velocity_xy, dtype=np.float32),
        "movement_direction": movement_direction,
        "facing_direction": facing_direction,
        "active_segment": active_segment,
        "segment_end_time": segment_end_time,
        "control_state": control_state,
        "cross_track_error": cross_track_error,
        "curvature_degrees": curvature_degrees,
        "constraint_index": constraint_index,
        "constraint_position": constraint_position,
        "constraint_distance": constraint_distance,
        "schedule_error_seconds": schedule_error_seconds,
        "speed_schedule_factor": speed_schedule_factor,
        "terminal_predicted_stop_distance": local_plan.terminal_predicted_stop_distance if closed_loop_controller is not None else 0.0,
        "terminal_remaining_distance": local_plan.terminal_remaining_distance if closed_loop_controller is not None else 0.0,
        "terminal_lateral_error": local_plan.terminal_lateral_error if closed_loop_controller is not None else 0.0,
        "arrived": arrived,
        "specific_target_source": specific_target_source,
        "safety_reason": static_safety_reason,
        "static_clearance_meters": static_clearance_meters,
        "safety_heading_offset_degrees": safety_heading_offset_degrees,
        "safety_speed_scale": safety_speed_scale,
    }
    return control, debug


def _convert_output(agent, qpos: np.ndarray, device: str):
    qpos_tensor = torch.from_numpy(qpos.astype(np.float32, copy=False)).unsqueeze(0).to(device)
    with torch.no_grad():
        positions_yup, rotations_yup = agent._converter.convert_mujoco_qpos_to_motion_transforms(qpos_tensor)
        # Convert the official motion-space Y-up transforms back to MuJoCo/Blender Z-up.
        transform = agent._converter.motion_to_mujoco_matrix.to(device)
        inverse = transform.transpose(0, 1)
        positions_zup = torch.matmul(transform, positions_yup[..., None])[..., 0]
        rotations_zup = torch.matmul(torch.matmul(transform, rotations_yup), inverse)
    return (
        positions_zup[0].cpu().numpy().astype(np.float32),
        rotations_zup[0].cpu().numpy().astype(np.float32),
    )


def _snapshot_current_model_feature(agent) -> np.ndarray | None:
    """Return the official MotionBricks motion feature for the next qpos frame.

    ``full_navigation_agent.get_next_frame`` advances an internal buffer cursor.
    We call this helper immediately before ``get_next_frame`` so the saved
    feature is aligned with the qpos frame we are about to export.  These are
    official MotionBricks model/clip features; we only copy them for later
    contact extraction and do not feed modified features back into inference.
    """

    features = agent.frames.get("model_features")
    if features is None:
        return None
    frame_index = int(getattr(agent, "_current_frame_idx", 0))
    frame_index = max(0, min(frame_index, int(features.shape[1]) - 1))
    return features[0, frame_index].detach().cpu().numpy().astype(np.float32, copy=True)


def _should_force_official_idle_generation(
    agent,
    control_state: str,
    *,
    enabled: bool,
) -> bool:
    """Keep a long official idle alive without modifying generated poses.

    The upstream agent deliberately returns ``False`` for idle-to-idle
    regeneration and pads its 30-frame startup clip to 64 frames by repeating
    the final pose. Force a normal official inference chunk shortly before the
    useful buffer is exhausted; subsequent chunks are refreshed at the same
    controller cadence used for locomotion.
    """

    if not enabled or control_state != "SOFT_YIELD_IDLE":
        return False
    frames = agent.frames.get("mujoco_qpos")
    if frames is None or int(frames.shape[1]) <= 1:
        return False
    frame_index = int(getattr(agent, "_current_frame_idx", 0))
    useful_end = int(frames.shape[1]) - 1
    clip_holder = getattr(agent, "_clip_holder", None)
    if clip_holder is not None and getattr(clip_holder, "num_frames_per_clip", None) is not None:
        try:
            idle_mode_id = list(clip_holder.CLIPS.keys()).index("idle")
            useful_end = min(
                useful_end,
                int(clip_holder.num_frames_per_clip[idle_mode_id].item()) - 1,
            )
        except (ValueError, IndexError, AttributeError):
            pass
    refresh_margin = max(int(CONTROL_FRAMES), int(getattr(agent, "NUM_FRAMES_PER_TOKEN", 4)))
    return frame_index >= max(0, useful_end - refresh_margin)


def _extract_official_foot_contacts(
    agent,
    model_features: np.ndarray | None,
    device: str,
) -> tuple[np.ndarray | None, dict]:
    """Extract official foot-contact labels from MotionBricks model features.

    MotionBricks stores contact in the motion representation itself.  The
    navigation agent's ``model_features`` are the global representation subset,
    so use the official global motion representation indices instead of
    re-detecting contacts from foot height when possible.
    """

    if model_features is None or model_features.size == 0:
        return None, {"enabled": False, "reason": "no model features captured"}
    if model_features.ndim != 2:
        return None, {
            "enabled": False,
            "reason": f"unexpected model feature shape {tuple(model_features.shape)}",
        }

    candidates = [
        ("global_motion_rep", getattr(getattr(agent, "_motion_rep", None), "global_motion_rep", None)),
        ("local_motion_rep", getattr(getattr(agent, "_motion_rep", None), "local_motion_rep", None)),
        ("motion_rep", getattr(agent, "_motion_rep", None)),
    ]
    feature_dim = int(model_features.shape[1])
    for name, rep in candidates:
        indices = getattr(rep, "indices", {}) if rep is not None else {}
        contact_indices = indices.get("foot_contacts") if isinstance(indices, dict) else None
        if contact_indices is None or len(contact_indices) == 0:
            continue
        if int(np.max(contact_indices)) >= feature_dim:
            continue
        try:
            tensor = torch.from_numpy(model_features[None].astype(np.float32, copy=False)).to(device)
            with torch.no_grad():
                contacts = rep.extract_foot_contacts(
                    tensor,
                    is_normalized=False,
                    contact_thresh=0.5,
                )
            contacts_np = contacts[0].detach().cpu().numpy().astype(np.bool_)
            if contacts_np.ndim != 2 or contacts_np.shape[1] != 4:
                return None, {
                    "enabled": False,
                    "reason": f"official contact output had shape {tuple(contacts_np.shape)}",
                    "motion_rep": name,
                    "feature_dim": feature_dim,
                }
            return contacts_np, {
                "enabled": True,
                "source": "official_motionbricks_model_features",
                "motion_rep": name,
                "feature_dim": feature_dim,
                "contact_columns": [
                    "left_ankle_or_foot",
                    "left_toe",
                    "right_ankle_or_foot",
                    "right_toe",
                ],
                "contact_frames": int(np.any(contacts_np, axis=1).sum()),
            }
        except Exception as exc:  # keep generation robust; fall back to height detection
            return None, {
                "enabled": False,
                "reason": f"official contact extraction failed: {exc}",
                "motion_rep": name,
                "feature_dim": feature_dim,
            }

    return None, {
        "enabled": False,
        "reason": "no compatible official foot_contacts indices for captured feature dimension",
        "feature_dim": feature_dim,
    }


def _terminal_idle_hold_offsets(
    *,
    qpos_model: np.ndarray,
    control_states: list[str],
    goal_xy: np.ndarray,
    anchor_mode: str,
    blend_frames: int,
    stabilize_delay_frames: int,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    offsets = np.zeros((len(qpos_model), 2), dtype=np.float32)
    idle_start = -1
    for index, state in enumerate(control_states):
        if state in {"IDLE", "ARRIVE"}:
            idle_start = index
            break
    if idle_start < 0:
        return offsets, -1, -1, np.asarray([np.nan, np.nan], dtype=np.float32)

    stabilize_start = min(
        len(qpos_model) - 1,
        idle_start + max(int(stabilize_delay_frames), 0),
    )

    if anchor_mode == "goal":
        anchor_xy = np.asarray(goal_xy, dtype=np.float32).reshape(2)
    else:
        # Default: keep a slightly later generated idle position.  The first
        # idle frame can still be the model's stopping step, so anchoring there
        # can create a visible pop or a tiny backward slide.
        anchor_xy = qpos_model[stabilize_start, :2].astype(np.float32, copy=True)

    blend = max(int(blend_frames), 0)
    for index in range(stabilize_start, len(qpos_model)):
        wanted = anchor_xy - qpos_model[index, :2]
        if blend > 0:
            alpha = min(1.0, (index - stabilize_start + 1) / float(blend))
        else:
            alpha = 1.0
        offsets[index] = wanted.astype(np.float32) * float(alpha)
    return offsets, int(idle_start), int(stabilize_start), anchor_xy


def _lower_body_idle_indices(joint_names: np.ndarray, mode: str) -> np.ndarray:
    if mode == "feet_only":
        keywords = ("ankle", "toe")
    elif mode == "legs_no_pelvis":
        keywords = ("hip", "knee", "ankle", "toe")
    else:
        keywords = ("pelvis", "hip", "knee", "ankle", "toe")
    indices = [
        index
        for index, name in enumerate([str(value) for value in joint_names.tolist()])
        if any(keyword in name.lower() for keyword in keywords)
    ]
    return np.asarray(indices, dtype=np.int32)


def _upper_body_idle_indices_and_weights(joint_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices: list[int] = []
    weights: list[float] = []
    for index, value in enumerate(joint_names.tolist()):
        name = str(value).lower()
        weight = 0.0
        if "waist" in name:
            weight = 0.30
        elif "shoulder" in name:
            weight = 0.55
        elif "elbow" in name:
            weight = 0.75
        elif "wrist" in name:
            weight = 0.95
        elif "hand" in name:
            weight = 1.00
        if weight > 0.0:
            indices.append(index)
            weights.append(weight)
    return np.asarray(indices, dtype=np.int32), np.asarray(weights, dtype=np.float32)


def _freeze_terminal_idle_lower_body(
    joint_positions: np.ndarray,
    *,
    lower_body_indices: np.ndarray,
    idle_start: int,
    blend_frames: int,
) -> None:
    if idle_start < 0 or len(lower_body_indices) == 0:
        return
    anchor = joint_positions[idle_start, lower_body_indices].copy()
    blend = max(int(blend_frames), 0)
    for frame_index in range(idle_start, len(joint_positions)):
        if blend > 0:
            alpha = min(1.0, (frame_index - idle_start + 1) / float(blend))
        else:
            alpha = 1.0
        current = joint_positions[frame_index, lower_body_indices]
        joint_positions[frame_index, lower_body_indices] = (
            current * (1.0 - alpha) + anchor * alpha
        )


def _enhance_terminal_idle_upper_body(
    joint_positions: np.ndarray,
    *,
    upper_body_indices: np.ndarray,
    upper_body_weights: np.ndarray,
    idle_start: int,
    fps: float,
    amplitude: float,
    frequency: float,
    phase: float,
    blend_frames: int,
) -> None:
    if idle_start < 0 or len(upper_body_indices) == 0:
        return
    amplitude = max(float(amplitude), 0.0)
    frequency = max(float(frequency), 0.0)
    if amplitude <= 0.0 or frequency <= 0.0:
        return
    blend = max(int(blend_frames), 0)
    weights = upper_body_weights.astype(np.float32).reshape(-1, 1)
    for frame_index in range(idle_start, len(joint_positions)):
        time_seconds = (frame_index - idle_start) / max(float(fps), 1e-6)
        if blend > 0:
            alpha = min(1.0, (frame_index - idle_start + 1) / float(blend))
        else:
            alpha = 1.0
        slow = 2.0 * math.pi * frequency * time_seconds + phase
        fast = 2.0 * math.pi * frequency * 1.7 * time_seconds + phase * 0.37
        # Mostly vertical breathing and slight lateral shoulder/arm sway.
        offset = np.asarray(
            [
                0.22 * amplitude * math.sin(fast),
                0.12 * amplitude * math.sin(slow + math.pi * 0.5),
                amplitude * math.sin(slow),
            ],
            dtype=np.float32,
        )
        joint_positions[frame_index, upper_body_indices] += offset.reshape(1, 3) * weights * float(alpha)


def _smooth_terminal_idle_upper_body(
    joint_positions: np.ndarray,
    *,
    upper_body_indices: np.ndarray,
    idle_start: int,
    alpha: float,
    motion_scale: float,
    blend_frames: int,
) -> None:
    if idle_start < 0 or len(upper_body_indices) == 0:
        return
    alpha = float(np.clip(alpha, 0.01, 1.0))
    motion_scale = float(np.clip(motion_scale, 0.0, 3.0))
    blend = max(int(blend_frames), 0)
    anchor = joint_positions[idle_start, upper_body_indices].copy()
    smoothed = joint_positions[idle_start, upper_body_indices].copy()
    for frame_index in range(idle_start + 1, len(joint_positions)):
        current = joint_positions[frame_index, upper_body_indices]
        smoothed = smoothed * (1.0 - alpha) + current * alpha
        scaled = anchor + (smoothed - anchor) * motion_scale
        if blend > 0:
            mix = min(1.0, (frame_index - idle_start + 1) / float(blend))
        else:
            mix = 1.0
        joint_positions[frame_index, upper_body_indices] = current * (1.0 - mix) + scaled * mix


def _foot_planting_contact_indices(joint_names: np.ndarray) -> list[tuple[str, int]]:
    """Pick one stable representative foot joint per side for light planting."""

    lowered = [str(name).lower() for name in joint_names]
    groups: list[tuple[str, list[str]]] = [
        ("left", ["left_toe", "left_foot", "left_ankle_roll", "left_ankle_pitch"]),
        ("right", ["right_toe", "right_foot", "right_ankle_roll", "right_ankle_pitch"]),
    ]
    selected: list[tuple[str, int]] = []
    for side, patterns in groups:
        for pattern in patterns:
            match = next((index for index, name in enumerate(lowered) if pattern in name), None)
            if match is not None:
                selected.append((side, match))
                break
    return selected


def _foot_planting_side_groups(joint_names: np.ndarray) -> dict[str, list[int]]:
    lowered = [str(name).lower() for name in joint_names]
    groups: dict[str, list[int]] = {}
    patterns_by_side = {
        "left": ["left_toe", "left_foot", "left_ankle_roll"],
        "right": ["right_toe", "right_foot", "right_ankle_roll"],
    }
    for side, patterns in patterns_by_side.items():
        indices = [
            index
            for index, name in enumerate(lowered)
            if any(pattern in name for pattern in patterns)
        ]
        groups[side] = indices
    return groups


def _walking_mask_from_states(control_states: list[str], num_frames: int) -> np.ndarray:
    if not control_states:
        return np.ones(num_frames, dtype=np.bool_)
    mask = np.ones(num_frames, dtype=np.bool_)
    for index, state in enumerate(control_states[:num_frames]):
        upper = str(state).upper()
        if "IDLE" in upper or "ARRIVE" in upper:
            mask[index] = False
    return mask


def _remove_short_true_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    if min_frames <= 1:
        return mask
    cleaned = mask.copy()
    start = None
    for index, value in enumerate(np.r_[mask, False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            if index - start < min_frames:
                cleaned[start:index] = False
            start = None
    return cleaned


def _contact_foot_speed(
    joint_positions: np.ndarray,
    foot_indices: list[int],
    contact_mask: np.ndarray,
    fps: int,
) -> tuple[float, float]:
    if len(foot_indices) == 0 or not contact_mask.any():
        return 0.0, 0.0
    velocities = np.linalg.norm(
        np.diff(joint_positions[:, foot_indices, :2], axis=0),
        axis=2,
    ) * float(fps)
    mask = contact_mask[:-1]
    values = velocities[mask]
    if values.size == 0:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.percentile(values, 95))


def _apply_lightweight_foot_planting(
    *,
    qpos_array: np.ndarray,
    joint_positions: np.ndarray,
    joint_names: np.ndarray,
    control_states: list[str],
    official_foot_contacts: np.ndarray | None,
    official_foot_contact_info: dict | None,
    fps: int,
    height_margin: float,
    min_contact_frames: int,
    smoothing_alpha: float,
    max_offset: float,
) -> tuple[np.ndarray, dict]:
    """Reduce visible foot skate with small smooth foot-joint XY offsets.

    This is not a full IK solver. During detected contact runs, it keeps
    representative foot joints closer to their contact anchors without moving
    the generated root path.  When available, contact runs come from the
    official MotionBricks ``foot_contacts`` feature; height-based detection is
    only a fallback for older exports or incompatible feature tensors.
    """

    num_frames = len(joint_positions)
    offsets = np.zeros((num_frames, 2), dtype=np.float32)
    selected = _foot_planting_contact_indices(joint_names)
    if num_frames < 2 or not selected:
        return offsets, {
            "enabled": False,
            "reason": "no foot joints found",
            "selected_foot_joint_names": [],
        }

    foot_indices = [index for _, index in selected]
    foot_names = [str(joint_names[index]) for index in foot_indices]
    side_groups = _foot_planting_side_groups(joint_names)
    walking_mask = _walking_mask_from_states(control_states, num_frames)
    if not walking_mask.any():
        return offsets, {
            "enabled": False,
            "reason": "no walking frames",
            "selected_foot_joint_names": foot_names,
        }

    foot_positions = joint_positions[:, foot_indices, :]
    side_contacts = []
    desired_offsets = np.full((num_frames, len(foot_indices), 2), np.nan, dtype=np.float32)
    applied_joint_offsets = np.zeros((num_frames, len(joint_names), 2), dtype=np.float32)
    official_contacts_available = (
        official_foot_contacts is not None
        and official_foot_contacts.ndim == 2
        and official_foot_contacts.shape[0] == num_frames
        and official_foot_contacts.shape[1] == 4
    )
    contact_source = (
        "official_motionbricks_foot_contacts"
        if official_contacts_available
        else "height_percentile_fallback"
    )

    for foot_column, (_side, _joint_index) in enumerate(selected):
        if official_contacts_available:
            if _side == "left":
                contact = official_foot_contacts[:, 0] | official_foot_contacts[:, 1]
            else:
                contact = official_foot_contacts[:, 2] | official_foot_contacts[:, 3]
            contact = walking_mask & contact.astype(np.bool_)
        else:
            heights = foot_positions[:, foot_column, 2]
            low_height = float(np.percentile(heights[walking_mask], 12))
            contact = walking_mask & (heights <= low_height + float(height_margin))
        contact = _remove_short_true_runs(contact, int(min_contact_frames))
        side_contacts.append(contact)

        start = None
        for frame_index, value in enumerate(np.r_[contact, False]):
            if value and start is None:
                start = frame_index
            elif not value and start is not None:
                end = frame_index
                anchor_count = min(3, end - start)
                anchor = np.median(
                    foot_positions[start : start + anchor_count, foot_column, :2],
                    axis=0,
                )
                desired_offsets[start:end, foot_column, :] = (
                    anchor[None, :] - foot_positions[start:end, foot_column, :2]
                )
                start = None

    contact_mask = np.any(np.stack(side_contacts, axis=1), axis=1)
    alpha = float(np.clip(smoothing_alpha, 0.01, 1.0))
    limit = max(float(max_offset), 0.0)

    before_mean, before_p95 = _contact_foot_speed(joint_positions, foot_indices, contact_mask, fps)
    for foot_column, (side, representative_index) in enumerate(selected):
        target = np.zeros((num_frames, 2), dtype=np.float32)
        valid = np.isfinite(desired_offsets[:, foot_column, 0])
        target[valid] = desired_offsets[valid, foot_column, :]
        smoothed = np.zeros((num_frames, 2), dtype=np.float32)
        for frame_index in range(num_frames):
            previous = smoothed[frame_index - 1] if frame_index > 0 else np.zeros(2, dtype=np.float32)
            smoothed[frame_index] = previous * (1.0 - alpha) + target[frame_index] * alpha
            norm = float(np.linalg.norm(smoothed[frame_index]))
            if limit > 0.0 and norm > limit:
                smoothed[frame_index] *= limit / (norm + 1e-8)

        group_indices = side_groups.get(side) or [representative_index]
        for joint_index in group_indices:
            joint_positions[:, joint_index, :2] += smoothed
            applied_joint_offsets[:, joint_index, :] += smoothed
        offsets += smoothed / max(len(selected), 1)

    after_mean, after_p95 = _contact_foot_speed(joint_positions, foot_indices, contact_mask, fps)

    return offsets, {
        "enabled": True,
        "kind": "lightweight_foot_joint_planting_not_full_ik",
        "contact_source": contact_source,
        "official_foot_contacts": official_foot_contact_info or {"enabled": False, "reason": "not provided"},
        "selected_foot_joint_names": foot_names,
        "affected_joint_names": [
            str(joint_names[index])
            for indices in side_groups.values()
            for index in indices
        ],
        "contact_frames": int(contact_mask.sum()),
        "height_margin_meters": float(height_margin),
        "min_contact_frames": int(min_contact_frames),
        "smoothing_alpha": float(alpha),
        "max_offset_meters": float(limit),
        "max_applied_offset_meters": (
            float(np.linalg.norm(applied_joint_offsets, axis=2).max())
            if applied_joint_offsets.size
            else 0.0
        ),
        "mean_contact_foot_xy_speed_before_mps": before_mean,
        "p95_contact_foot_xy_speed_before_mps": before_p95,
        "mean_contact_foot_xy_speed_after_mps": after_mean,
        "p95_contact_foot_xy_speed_after_mps": after_p95,
    }


def main() -> None:
    args = parse_args()
    if not args.repo:
        raise SystemExit(
            "MotionBricks repository is required: pass --repo PATH or set MOTIONBRICKS_REPO."
        )
    repo = Path(args.repo).expanduser().resolve()
    paths_file = Path(args.paths).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if args.path_scale <= 0:
        raise ValueError("--path-scale must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    agent_selector = _resolve_agent_selector(args.agent)
    source_trajectory = load_path_trajectory(paths_file, agent_selector)
    safety_agent_id, safety_body_radius, planner_clearance = _load_agent_navigation_profile(
        paths_file,
        agent_selector,
        minimum_radius=args.g1_minimum_radius_meters,
    )
    navigation_schedule_path = (
        Path(args.navigation_schedule).expanduser().resolve()
        if args.navigation_schedule
        else None
    )
    navigation_schedule = NavigationSchedule.load(
        navigation_schedule_path,
        safety_agent_id,
    )
    static_safety_map = StaticSafetyMap.from_paths_json(paths_file) if args.static_safety else None
    static_safety_filter = None
    if static_safety_map is not None:
        static_safety_filter = PredictiveSafetyFilter(
            static_map=static_safety_map,
            static_extra_clearance=max(
                float(args.static_safety_extra_clearance_meters),
                0.0,
            ),
            prediction_horizon_seconds=args.static_safety_horizon_seconds,
            response_time_seconds=args.static_safety_response_seconds,
        )
        print(
            "static_safety: enabled, "
            f"grid={static_safety_map.walkable.shape[1]}x{static_safety_map.walkable.shape[0]}, "
            f"effective_radius={safety_body_radius:.3f}m"
        )
    elif args.static_safety:
        print("static_safety: unavailable (paths.json has no static_map; regenerate planner output)")
    else:
        print("static_safety: disabled")
    original_trajectory = source_trajectory.with_time_scale(args.motion_time_scale)
    start_delay_seconds = max(float(args.start_delay_seconds), 0.0)
    start_delay_soft_factor = float(np.clip(args.start_delay_soft_factor, 0.02, 1.0))
    effective_start_lag_seconds = start_delay_seconds
    trajectory = original_trajectory.make_continuous_control_plan(
        fps=FPS,
        position_smoothing_seconds=args.control_position_smoothing_seconds,
        speed_smoothing_seconds=args.control_speed_smoothing_seconds,
        turn_slowdown_degrees=args.turn_slowdown_degrees,
        turn_slowdown_min_factor=args.turn_slowdown_min_factor,
        safety_aware_smoothing=args.safety_aware_smoothing,
        max_smoothing_deviation_meters=args.control_max_smoothing_deviation_meters,
        turn_preserve_degrees=args.control_turn_preserve_degrees,
        turn_preserve_radius_meters=args.control_turn_preserve_radius_meters,
    )
    segment_breakpoints = None
    if args.segment_length > 0 and args.open_loop_time_control:
        segment_breakpoints = trajectory.segment_breakpoints(
            max_segment_length=args.segment_length,
            turn_split_degrees=args.turn_split_degrees,
            path_scale=args.path_scale,
        )
    closed_loop_controller = None
    if not args.open_loop_time_control:
        closed_loop_controller = ClosedLoopPathController(
            trajectory,
            path_scale=args.path_scale,
            lookahead_seconds=args.lookahead_seconds * max(0.85, min(1.35, float(args.tempo_match_gain))),
            min_lookahead_meters=args.min_lookahead_meters,
            max_lookahead_meters=args.max_lookahead_meters,
            position_gain=args.position_gain,
            max_position_gain=args.max_position_gain,
            arrival_tolerance_meters=args.arrival_tolerance_meters,
            stop_after_seconds=max(args.post_idle_seconds, 0.0),
            turn_slowdown_degrees=args.turn_slowdown_degrees,
            turn_slowdown_min_factor=args.turn_slowdown_min_factor,
            use_curvature_constraints=args.path_constraints,
            constraint_turn_degrees=args.constraint_turn_degrees,
            constraint_min_spacing_meters=args.constraint_min_spacing_meters,
            constraint_capture_radius_meters=args.constraint_capture_radius_meters,
            constraint_lookahead_meters=args.constraint_lookahead_meters,
            constraint_slowdown_radius_meters=args.constraint_slowdown_radius_meters,
            constraint_speed_factor=args.constraint_speed_factor,
            constraint_target_blend=args.constraint_target_blend,
            speed_schedule_correction=args.speed_schedule_correction,
            speed_schedule_min_factor=args.speed_schedule_min_factor,
            speed_schedule_max_factor=args.speed_schedule_max_factor,
        )
    control_end_time = trajectory.arrival_time + max(args.post_idle_seconds, 0.0)
    nominal_end_time = effective_start_lag_seconds + navigation_schedule.scene_time_for_control_time(control_end_time)
    end_time = nominal_end_time + max(float(args.max_arrival_extension_seconds), 0.0)
    if args.max_seconds is not None:
        end_time = min(end_time, max(args.max_seconds, 1.0 / FPS))
    num_frames = int(math.floor(end_time * FPS)) + 1
    sample_times = np.arange(num_frames, dtype=np.float32) / FPS

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"paths: {paths_file}")
    print(f"agent: {trajectory.agent_id}")
    print(
        f"source_duration: {source_trajectory.duration:.3f}s, "
        f"source_arrival: {source_trajectory.arrival_time:.3f}s"
    )
    print(
        f"motion_time_scale: {args.motion_time_scale:.3f}, "
        f"control_duration: {original_trajectory.duration:.3f}s, "
        f"control_arrival: {original_trajectory.arrival_time:.3f}s"
    )
    if start_delay_seconds > 0.0:
        print(
            "start_delay: "
            f"mode={args.start_delay_mode}, budget={start_delay_seconds:.3f}s, "
            f"soft_factor={start_delay_soft_factor:.3f}, effective_lag={effective_start_lag_seconds:.3f}s"
        )
    print(
        "continuous_control: "
        f"position_smoothing={args.control_position_smoothing_seconds:.2f}s, "
        f"speed_smoothing={args.control_speed_smoothing_seconds:.2f}s, "
        f"lookahead={args.lookahead_seconds:.2f}s, "
        f"position_gain={args.position_gain:.2f}"
    )
    print(
        "controller: "
        + (
            "closed-loop actual-root feedback"
            if closed_loop_controller is not None
            else "open-loop time-indexed path control"
        )
    )
    if closed_loop_controller is not None:
        print(
            "closed_loop: "
            f"lookahead_meters=[{args.min_lookahead_meters:.2f}, {args.max_lookahead_meters:.2f}], "
            f"max_position_gain={args.max_position_gain:.2f}, "
            f"arrival_tolerance={args.arrival_tolerance_meters:.2f}m, "
            f"speed_schedule_correction={args.speed_schedule_correction:.2f}, "
            f"tempo_match_gain={args.tempo_match_gain:.2f}"
        )
        print(
            "path_constraints: "
            f"enabled={args.path_constraints}, "
            f"count={len(closed_loop_controller.constraint_indices)}, "
            f"turn_threshold={args.constraint_turn_degrees:.1f}deg"
        )
    if segment_breakpoints is not None:
        print(f"path_segments: {len(segment_breakpoints) - 1} (segment_length={args.segment_length:.2f}m)")
    print(f"generating: {num_frames} frames ({end_time:.3f}s) at {FPS} FPS")
    print(f"device: {args.device}")
    load_start = time.perf_counter()
    agent, checkpoint_paths, motionbricks_dir = _load_official_agent(repo, args.device)
    print(f"official models loaded in {time.perf_counter() - load_start:.1f}s")

    agent.reset()
    initial_route_direction_xy = _first_route_direction(trajectory)
    initial_heading_rotation_degrees = 0.0
    if args.initial_facing == "path":
        initial_heading_rotation_degrees = _align_initial_agent_heading(
            agent,
            initial_route_direction_xy,
        )
        print(
            "initial_facing: path, "
            f"direction=({initial_route_direction_xy[0]:.4f}, {initial_route_direction_xy[1]:.4f}), "
            f"root_rotation={initial_heading_rotation_degrees:.2f}deg"
        )
    else:
        print("initial_facing: clip")
    generated_qpos: list[np.ndarray] = []
    generated_model_features: list[np.ndarray] = []
    mode_ids: list[int] = []
    desired_positions: list[np.ndarray] = []
    target_positions: list[np.ndarray] = []
    desired_speeds: list[float] = []
    active_segments: list[int] = []
    control_states: list[str] = []
    progress_times: list[float] = []
    schedule_errors: list[float] = []
    speed_schedule_factors: list[float] = []
    cross_track_errors: list[float] = []
    curvature_degrees: list[float] = []
    constraint_indices: list[int] = []
    constraint_positions: list[np.ndarray] = []
    constraint_distances: list[float] = []
    arrived_flags: list[bool] = []
    safety_reasons: list[str] = []
    static_clearances: list[float] = []
    safety_heading_offsets: list[float] = []
    safety_speed_scales: list[float] = []
    navigation_speed_scales: list[float] = []
    measured_root_velocities: list[np.ndarray] = []
    generated_chunks = 0
    last_locomotion_facing_xy: np.ndarray | None = None
    terminal_idle_facing_lock_xy: np.ndarray | None = None
    terminal_idle_position_lock_xy: np.ndarray | None = None
    start_delay_facing_lock_xy: np.ndarray | None = None
    terminal_idle_entry_frame = -1
    terminal_idle_facing_lock_frame = -1
    terminal_idle_position_lock_frame = -1

    inference_start = time.perf_counter()
    terminal_idle_settle_frames = int(round(max(float(args.terminal_idle_stabilize_delay_seconds), 0.0) * FPS))
    for frame_index, sim_time in enumerate(sample_times):
        delayed_control_time = _delayed_control_time(
            float(sim_time),
            start_delay_seconds=start_delay_seconds,
            mode=args.start_delay_mode,
            soft_factor=start_delay_soft_factor,
        )
        control_time = navigation_schedule.control_time_at(delayed_control_time)
        navigation_speed_scale = navigation_schedule.scale_at(float(sim_time))
        feature_snapshot = _snapshot_current_model_feature(agent)
        qpos = np.asarray(agent.get_next_frame(), dtype=np.float32)
        generated_qpos.append(qpos.copy())
        velocity_window = min(3, len(generated_qpos) - 1)
        if velocity_window > 0:
            measured_root_velocity_xy = (
                (generated_qpos[-1][:2] - generated_qpos[-1 - velocity_window][:2])
                * (FPS / float(velocity_window))
            ).astype(np.float32)
        else:
            measured_root_velocity_xy = np.zeros(2, dtype=np.float32)
        if feature_snapshot is not None:
            generated_model_features.append(feature_snapshot)
        control, debug = _make_control(
            agent,
            trajectory,
            segment_breakpoints,
            closed_loop_controller,
            float(control_time),
            qpos,
            measured_root_velocity_xy,
            args,
            args.device,
            (
                static_safety_filter
                if float(sim_time) + 1e-6 >= start_delay_seconds
                else None
            ),
            safety_agent_id,
            safety_body_radius,
            navigation_speed_scale,
        )
        if float(sim_time) < start_delay_seconds:
            if start_delay_facing_lock_xy is None:
                start_delay_facing_lock_xy = _qpos_heading_xy(
                    qpos,
                    np.asarray([1.0, 0.0], dtype=np.float32),
                )
            prep_seconds = max(float(args.start_prep_seconds), 0.0)
            if prep_seconds > 1e-6:
                prep_phase = float(
                    np.clip(
                        (float(sim_time) - (start_delay_seconds - prep_seconds)) / prep_seconds,
                        0.0,
                        1.0,
                    )
                )
                prep_phase = prep_phase * prep_phase * (3.0 - 2.0 * prep_phase)
            else:
                prep_phase = 0.0
            planned_facing = unit_direction(
                np.asarray(debug["facing_direction"], dtype=np.float32),
                start_delay_facing_lock_xy,
            ).astype(np.float32)
            start_facing = unit_direction(
                start_delay_facing_lock_xy * (1.0 - prep_phase) + planned_facing * prep_phase,
                start_delay_facing_lock_xy,
            ).astype(np.float32)
            start_xyz = _planner_xy_to_mujoco_xyz(np.asarray(qpos[:2], dtype=np.float32))
            if args.start_delay_mode == "hard":
                facing_xyz = _planner_xy_to_mujoco_xyz(start_facing)
                control["facing_direction"] = torch.from_numpy(facing_xyz).view(1, 3)
                if "specific_target_headings" in control:
                    locked_heading = math.atan2(float(start_facing[1]), float(start_facing[0]))
                    control["specific_target_headings"] = torch.full(
                        (1, agent.NUM_FRAMES_PER_TOKEN), locked_heading, dtype=torch.float32
                    )
                debug["facing_direction"] = start_facing.copy()
                delay_mode_name, delay_mode_id, delay_allowed = _mode_and_tokens(
                    agent,
                    0.0,
                    args.idle_speed_threshold,
                    args.slow_walk_threshold,
                    force_name="slow_walk",
                )
                control["movement_direction"] = torch.zeros((1, 3), dtype=torch.float32)
                control["mode"] = torch.tensor([delay_mode_id], dtype=torch.int64)
                control["target_vel"] = torch.tensor([0.0], dtype=torch.float32)
                if delay_allowed is not None:
                    control["allowed_pred_num_tokens"] = delay_allowed
                elif "allowed_pred_num_tokens" in control:
                    del control["allowed_pred_num_tokens"]
                if "specific_target_positions" in control:
                    control["specific_target_positions"] = torch.from_numpy(
                        np.repeat(start_xyz[None, :], agent.NUM_FRAMES_PER_TOKEN, axis=0)
                    ).view(1, agent.NUM_FRAMES_PER_TOKEN, 3)
                    control["has_specific_target"] = torch.tensor([[True]], dtype=torch.int32)
                debug["mode"] = delay_mode_name
                debug["control_state"] = "START_PREP" if prep_phase > 0.0 else "START_DELAY"
                debug["desired_speed"] = 0.0
                debug["movement_direction"] = np.zeros(2, dtype=np.float32)
                debug["target_position"] = np.asarray(qpos[:2], dtype=np.float32).copy()
                debug["desired_position"] = np.asarray(qpos[:2], dtype=np.float32).copy()
                debug["cross_track_error"] = 0.0
            else:
                # Soft yielding is intentionally split into two phases:
                #
                # 1) WAIT: use the official idle mode with a locked near target.
                #    Feeding an almost-zero slow_walk speed can make the root
                #    drift or produce large sideways correction steps, because
                #    the model is still trying to satisfy a future locomotion
                #    target while being asked to barely move.
                #
                # 2) PREP: during the last ``start_prep_seconds`` before the
                #    scheduled departure, ramp into a real low walking speed
                #    and use a short forward target window aligned with the
                #    path tangent. This keeps the transition MB-native without
                #    asking for a physically awkward "0.02 m/s walk".
                desired_base_speed = float(control["target_vel"].view(-1)[0].item())
                prep_min_speed = max(float(args.start_prep_min_speed), args.idle_speed_threshold)
                if prep_phase <= 1e-5 or desired_base_speed <= args.idle_speed_threshold:
                    wait_mode_name, wait_mode_id, wait_allowed = _mode_and_tokens(
                        agent,
                        0.0,
                        args.idle_speed_threshold,
                        args.slow_walk_threshold,
                        force_name="idle",
                    )
                    facing_xyz = _planner_xy_to_mujoco_xyz(start_facing)
                    control["movement_direction"] = torch.zeros((1, 3), dtype=torch.float32)
                    control["facing_direction"] = torch.from_numpy(facing_xyz).view(1, 3)
                    control["mode"] = torch.tensor([wait_mode_id], dtype=torch.int64)
                    control["target_vel"] = torch.tensor([0.0], dtype=torch.float32)
                    if wait_allowed is not None:
                        control["allowed_pred_num_tokens"] = wait_allowed
                    elif "allowed_pred_num_tokens" in control:
                        del control["allowed_pred_num_tokens"]
                    if "specific_target_positions" in control:
                        control["specific_target_positions"] = torch.from_numpy(
                            np.repeat(start_xyz[None, :], agent.NUM_FRAMES_PER_TOKEN, axis=0)
                        ).view(1, agent.NUM_FRAMES_PER_TOKEN, 3)
                        control["has_specific_target"] = torch.tensor([[True]], dtype=torch.int32)
                    if "specific_target_headings" in control:
                        wait_heading = math.atan2(float(start_facing[1]), float(start_facing[0]))
                        control["specific_target_headings"] = torch.full(
                            (1, agent.NUM_FRAMES_PER_TOKEN), wait_heading, dtype=torch.float32
                        )
                    debug["mode"] = wait_mode_name
                    debug["control_state"] = "SOFT_YIELD_IDLE"
                    debug["desired_speed"] = 0.0
                    debug["movement_direction"] = np.zeros(2, dtype=np.float32)
                    debug["facing_direction"] = start_facing.copy()
                    debug["target_position"] = np.asarray(qpos[:2], dtype=np.float32).copy()
                    debug["desired_position"] = np.asarray(qpos[:2], dtype=np.float32).copy()
                    debug["cross_track_error"] = 0.0
                    if "effective_desired_speed" in debug:
                        debug["effective_desired_speed"] = 0.0
                else:
                    movement_xy = unit_direction(
                        np.asarray(debug["movement_direction"], dtype=np.float32),
                        planned_facing,
                    ).astype(np.float32)
                    soft_facing = unit_direction(
                        start_facing * (1.0 - prep_phase) + movement_xy * prep_phase,
                        movement_xy,
                    ).astype(np.float32)
                    prep_speed_target = max(
                        prep_min_speed,
                        desired_base_speed * max(start_delay_soft_factor, 0.05),
                    )
                    scaled_speed = float(
                        min(desired_base_speed, prep_speed_target * prep_phase)
                    )
                    soft_xyz = _planner_xy_to_mujoco_xyz(soft_facing)
                    control["movement_direction"] = torch.from_numpy(soft_xyz).view(1, 3)
                    control["facing_direction"] = torch.from_numpy(soft_xyz).view(1, 3)
                    if "specific_target_positions" in control:
                        horizon = max(float(args.start_prep_target_horizon_seconds), 0.10)
                        frame_seconds = np.arange(agent.NUM_FRAMES_PER_TOKEN, dtype=np.float32) / float(FPS)
                        frame_seconds = np.minimum(frame_seconds, horizon)
                        start_xy = np.asarray(qpos[:2], dtype=np.float32)
                        local_positions_xy = (
                            start_xy[None, :]
                            + soft_facing[None, :] * (scaled_speed * frame_seconds[:, None])
                        ).astype(np.float32)
                        local_positions_xyz = np.stack(
                            [_planner_xy_to_mujoco_xyz(xy) for xy in local_positions_xy],
                            axis=0,
                        ).astype(np.float32)
                        control["specific_target_positions"] = torch.from_numpy(
                            local_positions_xyz
                        ).view(1, agent.NUM_FRAMES_PER_TOKEN, 3)
                        control["has_specific_target"] = torch.tensor([[True]], dtype=torch.int32)
                    if "specific_target_headings" in control:
                        soft_heading = math.atan2(float(soft_facing[1]), float(soft_facing[0]))
                        control["specific_target_headings"] = torch.full(
                            (1, agent.NUM_FRAMES_PER_TOKEN), soft_heading, dtype=torch.float32
                        )
                    mode_name, mode_id, allowed = _mode_and_tokens(
                        agent,
                        scaled_speed,
                        args.idle_speed_threshold,
                        args.slow_walk_threshold,
                        force_name="slow_walk",
                    )
                    control["mode"] = torch.tensor([mode_id], dtype=torch.int64)
                    control["target_vel"] = torch.tensor([max(scaled_speed, 0.0)], dtype=torch.float32)
                    if allowed is not None:
                        control["allowed_pred_num_tokens"] = allowed
                    elif "allowed_pred_num_tokens" in control:
                        del control["allowed_pred_num_tokens"]
                    debug["mode"] = mode_name
                    debug["control_state"] = "SOFT_YIELD_PREP"
                    debug["desired_speed"] = scaled_speed
                    debug["movement_direction"] = soft_facing.copy()
                    debug["facing_direction"] = soft_facing.copy()
                    debug["target_position"] = (
                        np.asarray(qpos[:2], dtype=np.float32)
                        + soft_facing * scaled_speed * max(float(args.start_prep_target_horizon_seconds), 0.10)
                    ).astype(np.float32)
                    if "effective_desired_speed" in debug:
                        debug["effective_desired_speed"] = scaled_speed
        is_terminal_wait = str(debug["control_state"]) in {"IDLE", "ARRIVE"}
        if args.terminal_idle_strategy == "zero_velocity_walk":
            if not is_terminal_wait:
                if args.terminal_idle_lock_facing:
                    last_locomotion_facing_xy = unit_direction(
                        np.asarray(debug["facing_direction"], dtype=np.float32),
                        np.asarray([1.0, 0.0], dtype=np.float32),
                    ).astype(np.float32)
            else:
                if terminal_idle_entry_frame < 0:
                    terminal_idle_entry_frame = frame_index
                if (
                    args.terminal_idle_lock_position
                    and terminal_idle_position_lock_xy is None
                    and frame_index >= terminal_idle_entry_frame + terminal_idle_settle_frames
                ):
                    terminal_idle_position_lock_xy = np.asarray(qpos[:2], dtype=np.float32).copy()
                    terminal_idle_position_lock_frame = frame_index
                if args.terminal_idle_lock_position:
                    # Before the settle delay has elapsed, keep the target on the
                    # current generated root instead of the planner goal. This
                    # gives MotionBricks time to finish its own stopping step
                    # without being pulled forward or pulled back to an early
                    # anchor. After the settle frame, hold that stable root.
                    if args.terminal_idle_anchor == "goal":
                        target_lock_xy = (
                            (trajectory.positions_xy[-1] - trajectory.origin_xy)
                            * float(args.path_scale)
                        ).astype(np.float32)
                    else:
                        target_lock_xy = (
                            terminal_idle_position_lock_xy
                            if terminal_idle_position_lock_xy is not None
                            else np.asarray(qpos[:2], dtype=np.float32)
                        )
                    locked_target_xyz = _planner_xy_to_mujoco_xyz(target_lock_xy)
                    if "specific_target_positions" in control:
                        control["specific_target_positions"] = torch.from_numpy(
                            np.repeat(locked_target_xyz[None, :], agent.NUM_FRAMES_PER_TOKEN, axis=0)
                        ).view(1, agent.NUM_FRAMES_PER_TOKEN, 3)
                        control["has_specific_target"] = torch.tensor([[True]], dtype=torch.int32)
                    debug["target_position"] = target_lock_xy.copy()
                    debug["desired_position"] = target_lock_xy.copy()
                    debug["cross_track_error"] = float(
                        np.linalg.norm(np.asarray(qpos[:2], dtype=np.float32) - target_lock_xy)
                    )
                if args.terminal_idle_lock_facing:
                    if terminal_idle_facing_lock_xy is None:
                        terminal_idle_facing_lock_xy = unit_direction(
                            (
                                last_locomotion_facing_xy
                                if last_locomotion_facing_xy is not None
                                else np.asarray(debug["facing_direction"], dtype=np.float32)
                            ),
                            np.asarray([1.0, 0.0], dtype=np.float32),
                        ).astype(np.float32)
                        terminal_idle_facing_lock_frame = frame_index
                    locked_xyz = _planner_xy_to_mujoco_xyz(terminal_idle_facing_lock_xy)
                    control["facing_direction"] = torch.from_numpy(locked_xyz).view(1, 3)
                    control["movement_direction"] = torch.zeros((1, 3), dtype=torch.float32)
                    control["target_vel"] = torch.tensor([0.0], dtype=torch.float32)
                    if "specific_target_headings" in control:
                        locked_heading = math.atan2(
                            float(terminal_idle_facing_lock_xy[1]),
                            float(terminal_idle_facing_lock_xy[0]),
                        )
                        control["specific_target_headings"] = torch.full(
                            (1, agent.NUM_FRAMES_PER_TOKEN), locked_heading, dtype=torch.float32
                        )
                    debug["facing_direction"] = terminal_idle_facing_lock_xy.copy()
                    debug["movement_direction"] = np.zeros(2, dtype=np.float32)
                    debug["desired_speed"] = 0.0

        force_idle_generation = _should_force_official_idle_generation(
            agent,
            str(debug["control_state"]),
            enabled=bool(args.continuous_official_idle),
        )
        features_before = agent.frames["model_features"]
        with torch.no_grad():
            agent.generate_new_frames(
                control,
                controller_dt=CONTROL_FRAMES / FPS,
                force_generation=force_idle_generation,
            )
        # The official agent replaces this tensor only when it runs a new model chunk.
        if agent.frames["model_features"] is not features_before:
            generated_chunks += 1

        mode_ids.append(list(agent._clip_holder.CLIPS.keys()).index(debug["mode"]))
        desired_positions.append(debug["desired_position"])
        target_positions.append(debug["target_position"])
        desired_speeds.append(debug["desired_speed"])
        active_segments.append(int(debug["active_segment"]))
        control_states.append(str(debug["control_state"]))
        progress_times.append(float(debug["segment_end_time"]))
        schedule_errors.append(float(debug["schedule_error_seconds"]))
        speed_schedule_factors.append(float(debug["speed_schedule_factor"]))
        cross_track_errors.append(float(debug["cross_track_error"]))
        curvature_degrees.append(float(debug["curvature_degrees"]))
        constraint_indices.append(int(debug["constraint_index"]))
        constraint_positions.append(debug["constraint_position"])
        constraint_distances.append(float(debug["constraint_distance"]))
        arrived_flags.append(bool(debug["arrived"]))
        safety_reasons.append(str(debug.get("safety_reason", "disabled")))
        static_clearance = debug.get("static_clearance_meters")
        static_clearances.append(float("nan") if static_clearance is None else float(static_clearance))
        safety_heading_offsets.append(float(debug.get("safety_heading_offset_degrees", 0.0)))
        safety_speed_scales.append(float(debug.get("safety_speed_scale", 1.0)))
        navigation_speed_scales.append(float(debug.get("navigation_speed_scale", 1.0)))
        measured_root_velocities.append(
            np.asarray(debug.get("measured_root_velocity", np.zeros(2)), dtype=np.float32)
        )

        if frame_index % (FPS * 2) == 0 or frame_index == num_frames - 1:
            elapsed = time.perf_counter() - inference_start
            print(
                f"frame {frame_index + 1}/{num_frames}, "
                f"t={sim_time:.2f}s, control_t={control_time:.2f}s, mode={debug['mode']}, "
                f"state={debug['control_state']}, "
                f"err={debug['cross_track_error']:.3f}m, elapsed={elapsed:.1f}s"
            )
        if (
            args.max_seconds is None
            and float(sim_time) + 1e-6 >= nominal_end_time
            and bool(debug["arrived"])
        ):
            print(f"arrival_complete: frame={frame_index}, scene_time={sim_time:.3f}s")
            break

    sample_times = sample_times[: len(generated_qpos)]
    num_frames = len(sample_times)
    if not arrived_flags or not arrived_flags[-1]:
        print(
            "WARNING: actual MotionBricks root did not satisfy arrival tolerance "
            f"within {float(sample_times[-1]):.3f}s"
        )

    control_sample_times = np.asarray(
        [
            navigation_schedule.control_time_at(
                _delayed_control_time(
                    float(time_value),
                    start_delay_seconds=start_delay_seconds,
                    mode=args.start_delay_mode,
                    soft_factor=start_delay_soft_factor,
                )
            )
            for time_value in sample_times
        ],
        dtype=np.float32,
    )
    control_sample_times = np.clip(control_sample_times, 0.0, float(trajectory.duration))
    sampled_plan = original_trajectory.sample(control_sample_times, path_scale=args.path_scale)
    sampled_control_plan = trajectory.sample(control_sample_times, path_scale=args.path_scale)
    qpos_model = np.stack(generated_qpos).astype(np.float32)
    model_features_array = (
        np.stack(generated_model_features).astype(np.float32)
        if len(generated_model_features) == len(generated_qpos)
        else None
    )
    official_foot_contacts, official_foot_contact_info = _extract_official_foot_contacts(
        agent,
        model_features_array,
        args.device,
    )
    joint_positions_model, joint_rotations = _convert_output(agent, qpos_model, args.device)
    qpos_array = qpos_model.copy()
    joint_positions = joint_positions_model.copy()
    root_lock_offsets = sampled_plan["positions_xy"] - qpos_model[:, :2]
    terminal_idle_hold_offsets = np.zeros_like(root_lock_offsets, dtype=np.float32)
    terminal_idle_hold_start_frame = -1
    terminal_idle_stabilize_start_frame = -1
    terminal_idle_hold_anchor_xy = np.asarray([np.nan, np.nan], dtype=np.float32)
    if args.root_lock_to_planned_path:
        qpos_array[:, :2] = sampled_plan["positions_xy"]
        joint_positions[:, :, :2] += root_lock_offsets[:, None, :]
    elif (
        args.terminal_idle_strategy == "zero_velocity_walk"
        and args.terminal_idle_root_brake
        and terminal_idle_position_lock_xy is not None
        and terminal_idle_position_lock_frame >= 0
    ):
        blend = max(int(args.terminal_idle_hold_blend_frames), 1)
        for index in range(terminal_idle_position_lock_frame, len(qpos_model)):
            wanted = terminal_idle_position_lock_xy - qpos_model[index, :2]
            alpha = min(1.0, (index - terminal_idle_position_lock_frame + 1) / float(blend))
            terminal_idle_hold_offsets[index] = wanted.astype(np.float32) * float(alpha)
        qpos_array[:, :2] += terminal_idle_hold_offsets
        joint_positions[:, :, :2] += terminal_idle_hold_offsets[:, None, :]
    elif args.terminal_idle_hold and args.terminal_idle_strategy != "zero_velocity_walk":
        stabilize_delay_frames = int(round(max(float(args.terminal_idle_stabilize_delay_seconds), 0.0) * FPS))
        (
            terminal_idle_hold_offsets,
            terminal_idle_hold_start_frame,
            terminal_idle_stabilize_start_frame,
            terminal_idle_hold_anchor_xy,
        ) = (
            _terminal_idle_hold_offsets(
                qpos_model=qpos_model,
                control_states=control_states,
                goal_xy=sampled_plan["positions_xy"][-1],
                anchor_mode=args.terminal_idle_anchor,
                blend_frames=args.terminal_idle_hold_blend_frames,
                stabilize_delay_frames=stabilize_delay_frames,
            )
        )
        qpos_array[:, :2] += terminal_idle_hold_offsets
        joint_positions[:, :, :2] += terminal_idle_hold_offsets[:, None, :]
    skeleton = agent._motion_rep.skeleton
    joint_names = np.asarray(skeleton.bone_order_names, dtype="U64")
    joint_parents = skeleton.joint_parents.detach().cpu().numpy().astype(np.int32)
    terminal_idle_lower_body_indices = _lower_body_idle_indices(joint_names, args.terminal_idle_freeze_mode)
    terminal_idle_upper_body_indices, terminal_idle_upper_body_weights = _upper_body_idle_indices_and_weights(joint_names)
    terminal_idle_body_stabilize_frame = terminal_idle_stabilize_start_frame
    if args.terminal_idle_strategy == "zero_velocity_walk" and terminal_idle_position_lock_frame >= 0:
        terminal_idle_body_stabilize_frame = terminal_idle_position_lock_frame
    if (
        args.terminal_idle_hold
        and args.terminal_idle_freeze_lower_body
        and not args.root_lock_to_planned_path
        and terminal_idle_body_stabilize_frame >= 0
    ):
        _freeze_terminal_idle_lower_body(
            joint_positions,
            lower_body_indices=terminal_idle_lower_body_indices,
            idle_start=terminal_idle_body_stabilize_frame,
            blend_frames=args.terminal_idle_hold_blend_frames,
        )
    if (
        args.terminal_idle_hold
        and args.terminal_idle_smooth_upper_body
        and not args.root_lock_to_planned_path
        and terminal_idle_body_stabilize_frame >= 0
    ):
        _smooth_terminal_idle_upper_body(
            joint_positions,
            upper_body_indices=terminal_idle_upper_body_indices,
            idle_start=terminal_idle_body_stabilize_frame,
            alpha=args.terminal_idle_upper_smooth_alpha,
            motion_scale=args.terminal_idle_upper_motion_scale,
            blend_frames=args.terminal_idle_hold_blend_frames,
        )
    if (
        args.terminal_idle_hold
        and args.terminal_idle_upper_sway
        and not args.root_lock_to_planned_path
        and terminal_idle_body_stabilize_frame >= 0
    ):
        _enhance_terminal_idle_upper_body(
            joint_positions,
            upper_body_indices=terminal_idle_upper_body_indices,
            upper_body_weights=terminal_idle_upper_body_weights,
            idle_start=terminal_idle_body_stabilize_frame,
            fps=FPS,
            amplitude=args.terminal_idle_upper_sway_amplitude,
            frequency=args.terminal_idle_upper_sway_frequency,
            phase=(args.seed % 1000) * 0.017,
            blend_frames=args.terminal_idle_hold_blend_frames,
        )

    foot_planting_offsets = np.zeros_like(root_lock_offsets, dtype=np.float32)
    foot_planting_stats = {
        "enabled": False,
        "reason": "disabled",
        "selected_foot_joint_names": [],
    }
    if args.foot_planting:
        foot_planting_offsets, foot_planting_stats = _apply_lightweight_foot_planting(
            qpos_array=qpos_array,
            joint_positions=joint_positions,
            joint_names=joint_names,
            control_states=control_states,
            official_foot_contacts=official_foot_contacts,
            official_foot_contact_info=official_foot_contact_info,
            fps=FPS,
            height_margin=args.foot_planting_height_margin,
            min_contact_frames=args.foot_planting_min_contact_frames,
            smoothing_alpha=args.foot_planting_smoothing_alpha,
            max_offset=args.foot_planting_max_offset,
        )

    metadata = {
        "format": "motionbricks-path-animation-v1",
        "generator": "external adapter using unmodified NVIDIA MotionBricks full inference",
        "fps": FPS,
        "agent_id": trajectory.agent_id,
        "source_paths_json": str(paths_file),
        "source_usd_file": original_trajectory.source_usd_file,
        "source_up_axis": original_trajectory.source_up_axis,
        "source_coordinate_axes": list(original_trajectory.source_coordinate_axes),
        "source_origin_xy": original_trajectory.origin_xy.tolist(),
        # The official agent works in a local frame whose first root position
        # is (0, 0). Keep the planner-space origin so downstream exporters can
        # restore the generated motion to the scene's world coordinates.
        "world_origin_xy": (original_trajectory.origin_xy * args.path_scale).tolist(),
        "path_scale_to_meters": args.path_scale,
        "output_coordinate_system": "right-handed Z-up, X/Y ground plane (MuJoCo/Blender compatible)",
        "repo": str(repo),
        "motionbricks_subproject": str(motionbricks_dir),
        "checkpoints": checkpoint_paths,
        "seed": args.seed,
        "official_model_chain": ["root", "pose", "VQVAE decoder"],
        "frames": int(num_frames),
        "duration_seconds": float(sample_times[-1]),
        "nominal_end_time_seconds": float(nominal_end_time),
        "max_arrival_extension_seconds": float(args.max_arrival_extension_seconds),
        "arrival_satisfied_at_end": bool(arrived_flags[-1]) if arrived_flags else False,
        "generated_chunks": int(generated_chunks),
        "specific_target_tracking": not args.no_specific_target,
        "initial_facing": args.initial_facing,
        "initial_route_direction_xy": initial_route_direction_xy.tolist(),
        "initial_heading_rotation_degrees": float(initial_heading_rotation_degrees),
        "static_safety_enabled": static_safety_filter is not None,
        "static_safety_map_available": static_safety_map is not None,
        "navigation_effective_body_radius_meters": float(safety_body_radius),
        "navigation_schedule": (
            str(navigation_schedule_path) if navigation_schedule_path is not None else None
        ),
        "static_safety_extra_clearance_meters": float(
            max(args.static_safety_extra_clearance_meters, planner_clearance)
        ),
        "static_safety_horizon_seconds": float(args.static_safety_horizon_seconds),
        "static_safety_response_seconds": float(args.static_safety_response_seconds),
        "specific_target_mode": args.specific_target_mode,
        "specific_target_future_seconds": float(args.specific_target_future_seconds),
        "specific_target_schedule_blend": float(args.specific_target_schedule_blend),
        "motion_time_scale": float(args.motion_time_scale),
        "start_delay_seconds": float(start_delay_seconds),
        "start_delay_mode": args.start_delay_mode,
        "start_delay_soft_factor": float(start_delay_soft_factor),
        "effective_start_lag_seconds": float(effective_start_lag_seconds),
        "start_prep_seconds": float(args.start_prep_seconds),
        "continuous_official_idle": bool(args.continuous_official_idle),
        "speed_schedule_correction": float(args.speed_schedule_correction),
        "speed_schedule_min_factor": float(args.speed_schedule_min_factor),
        "speed_schedule_max_factor": float(args.speed_schedule_max_factor),
        "tempo_match_gain": float(args.tempo_match_gain),
        "specific_target_note": (
            "MotionBricks future target frames are sampled along the path, carrying short-horizon velocity information; sampling time softly blends generated-root progress with planner schedule."
            if args.specific_target_mode == "trajectory" and not args.no_specific_target
            else "MotionBricks specific target uses one repeated point or is disabled."
        ),
        "continuous_path_control": True,
        "closed_loop_path_control": closed_loop_controller is not None,
        "controller_feedback": (
            "actual generated qpos root projected onto planner path"
            if closed_loop_controller is not None
            else "simulation time sampled directly from planner path"
        ),
        "closed_loop_min_lookahead_meters": float(args.min_lookahead_meters),
        "closed_loop_max_lookahead_meters": float(args.max_lookahead_meters),
        "closed_loop_max_position_gain": float(args.max_position_gain),
        "closed_loop_arrival_tolerance_meters": float(args.arrival_tolerance_meters),
        "control_position_smoothing_seconds": float(args.control_position_smoothing_seconds),
        "control_speed_smoothing_seconds": float(args.control_speed_smoothing_seconds),
        "safety_aware_smoothing": bool(args.safety_aware_smoothing),
        "control_max_smoothing_deviation_meters": float(args.control_max_smoothing_deviation_meters),
        "control_turn_preserve_degrees": float(args.control_turn_preserve_degrees),
        "control_turn_preserve_radius_meters": float(args.control_turn_preserve_radius_meters),
        "turn_slowdown_degrees": float(args.turn_slowdown_degrees),
        "turn_slowdown_min_factor": float(args.turn_slowdown_min_factor),
        "path_constraints_enabled": bool(args.path_constraints),
        "constraint_turn_degrees": float(args.constraint_turn_degrees),
        "constraint_min_spacing_meters": float(args.constraint_min_spacing_meters),
        "constraint_capture_radius_meters": float(args.constraint_capture_radius_meters),
        "constraint_lookahead_meters": float(args.constraint_lookahead_meters),
        "constraint_slowdown_radius_meters": float(args.constraint_slowdown_radius_meters),
        "constraint_speed_factor": float(args.constraint_speed_factor),
        "constraint_target_blend": float(args.constraint_target_blend),
        "startup_ramp_seconds": float(args.startup_ramp_seconds),
        "startup_min_speed_factor": float(args.startup_min_speed_factor),
        "startup_launch_note": (
            "Early-motion speed is smoothly ramped from a low factor to reduce start-up foot slip before the model settles into full walking."
        ),
        "segmented_path_control": segment_breakpoints is not None,
        "segment_length_meters": float(args.segment_length),
        "turn_split_degrees": float(args.turn_split_degrees),
        "root_lock_to_planned_path": bool(args.root_lock_to_planned_path),
        "root_lock_note": (
            "Generated MotionBricks local body motion is translated so the root follows the planner path."
            if args.root_lock_to_planned_path
            else (
                "After route arrival, terminal frames are generated as zero-velocity slow-walk controls without terminal post-processing."
                if args.terminal_idle_strategy == "zero_velocity_walk"
                else (
                "Walking root path is the raw MotionBricks model output; terminal idle frames are anchored in place."
                if args.terminal_idle_hold
                else "Root path is the raw MotionBricks model output."
                )
            )
        ),
        "terminal_idle_strategy": args.terminal_idle_strategy,
        "terminal_idle_lock_facing": bool(
            args.terminal_idle_strategy == "zero_velocity_walk"
            and args.terminal_idle_lock_facing
        ),
        "terminal_idle_facing_lock_frame": int(terminal_idle_facing_lock_frame),
        "terminal_idle_facing_lock_xy": (
            terminal_idle_facing_lock_xy.tolist()
            if terminal_idle_facing_lock_xy is not None
            else [float("nan"), float("nan")]
        ),
        "terminal_idle_lock_position": bool(
            args.terminal_idle_strategy == "zero_velocity_walk"
            and args.terminal_idle_lock_position
        ),
        "terminal_idle_position_lock_xy": (
            terminal_idle_position_lock_xy.tolist()
            if terminal_idle_position_lock_xy is not None
            else [float("nan"), float("nan")]
        ),
        "terminal_idle_position_lock_frame": int(terminal_idle_position_lock_frame),
        "terminal_idle_entry_frame": int(terminal_idle_entry_frame),
        "terminal_idle_settle_frames_before_position_lock": int(terminal_idle_settle_frames),
        "terminal_idle_root_brake": bool(
            args.terminal_idle_strategy == "zero_velocity_walk"
            and args.terminal_idle_root_brake
            and terminal_idle_position_lock_xy is not None
        ),
        "terminal_idle_hold": bool(
            args.terminal_idle_hold
            and args.terminal_idle_strategy != "zero_velocity_walk"
            and not args.root_lock_to_planned_path
        ),
        "terminal_idle_anchor": args.terminal_idle_anchor,
        "terminal_idle_hold_blend_frames": int(args.terminal_idle_hold_blend_frames),
        "terminal_idle_stabilize_delay_seconds": float(args.terminal_idle_stabilize_delay_seconds),
        "terminal_idle_hold_start_frame": int(terminal_idle_hold_start_frame),
        "terminal_idle_stabilize_start_frame": int(terminal_idle_stabilize_start_frame),
        "terminal_idle_body_stabilize_frame": int(terminal_idle_body_stabilize_frame),
        "terminal_idle_hold_anchor_xy": terminal_idle_hold_anchor_xy.tolist(),
        "terminal_idle_freeze_lower_body": bool(
            args.terminal_idle_hold
            and args.terminal_idle_freeze_lower_body
            and not args.root_lock_to_planned_path
            and terminal_idle_body_stabilize_frame >= 0
        ),
        "terminal_idle_freeze_mode": args.terminal_idle_freeze_mode,
        "terminal_idle_lower_body_joint_names": joint_names[terminal_idle_lower_body_indices].tolist(),
        "terminal_idle_smooth_upper_body": bool(
            args.terminal_idle_hold
            and args.terminal_idle_smooth_upper_body
            and not args.root_lock_to_planned_path
            and terminal_idle_body_stabilize_frame >= 0
        ),
        "terminal_idle_upper_smooth_alpha": float(args.terminal_idle_upper_smooth_alpha),
        "terminal_idle_upper_motion_scale": float(args.terminal_idle_upper_motion_scale),
        "terminal_idle_upper_sway": bool(
            args.terminal_idle_hold
            and args.terminal_idle_upper_sway
            and not args.root_lock_to_planned_path
            and terminal_idle_body_stabilize_frame >= 0
        ),
        "terminal_idle_upper_sway_amplitude": float(args.terminal_idle_upper_sway_amplitude),
        "terminal_idle_upper_sway_frequency": float(args.terminal_idle_upper_sway_frequency),
        "terminal_idle_upper_body_joint_names": joint_names[terminal_idle_upper_body_indices].tolist(),
        "foot_planting": bool(args.foot_planting),
        "foot_planting_note": (
            "Lightweight export-time foot-joint XY correction for planted feet; prefers official MotionBricks foot_contacts when available, not a full IK solve."
            if args.foot_planting
            else "Disabled; walking output is MotionBricks-generated without foot planting post-processing."
        ),
        "foot_planting_stats": foot_planting_stats,
        "official_foot_contacts": official_foot_contact_info,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        fps=np.asarray(FPS, dtype=np.int32),
        times=sample_times.astype(np.float32),
        qpos=qpos_array,
        qpos_model_raw=qpos_model,
        model_features=(
            model_features_array
            if model_features_array is not None
            else np.empty((0, 0), dtype=np.float32)
        ),
        official_foot_contacts=(
            official_foot_contacts.astype(np.bool_)
            if official_foot_contacts is not None
            else np.empty((0, 4), dtype=np.bool_)
        ),
        qpos_world=np.column_stack(
            [
                qpos_array[:, 0] + original_trajectory.origin_xy[0] * args.path_scale,
                qpos_array[:, 1] + original_trajectory.origin_xy[1] * args.path_scale,
                qpos_array[:, 2:],
            ]
        ).astype(np.float32),
        joint_names=joint_names,
        joint_parents=joint_parents,
        joint_positions=joint_positions,
        joint_positions_model_raw=joint_positions_model,
        joint_positions_world=(
            joint_positions
            + np.asarray(
                [original_trajectory.origin_xy[0] * args.path_scale, original_trajectory.origin_xy[1] * args.path_scale, 0.0],
                dtype=np.float32,
            )[None, None, :]
        ).astype(np.float32),
        joint_rotations=joint_rotations,
        planned_positions_xy=sampled_plan["positions_xy"],
        planned_positions_world_xy=(
            sampled_plan["positions_xy"]
            + original_trajectory.origin_xy[None, :] * args.path_scale
        ).astype(np.float32),
        planned_velocities_xy=sampled_plan["velocities_xy"],
        planned_speeds=sampled_plan["speeds"],
        control_plan_positions_xy=sampled_control_plan["positions_xy"],
        control_plan_positions_world_xy=(
            sampled_control_plan["positions_xy"]
            + original_trajectory.origin_xy[None, :] * args.path_scale
        ).astype(np.float32),
        control_plan_velocities_xy=sampled_control_plan["velocities_xy"],
        control_plan_speeds=sampled_control_plan["speeds"],
        control_mode_ids=np.asarray(mode_ids, dtype=np.int32),
        control_desired_positions_xy=np.asarray(desired_positions, dtype=np.float32),
        control_target_positions_xy=np.asarray(target_positions, dtype=np.float32),
        control_desired_speeds=np.asarray(desired_speeds, dtype=np.float32),
        control_active_segments=np.asarray(active_segments, dtype=np.int32),
        control_states=np.asarray(control_states, dtype="U24"),
        control_progress_times=np.asarray(progress_times, dtype=np.float32),
        control_schedule_errors=np.asarray(schedule_errors, dtype=np.float32),
        control_speed_schedule_factors=np.asarray(speed_schedule_factors, dtype=np.float32),
        control_cross_track_errors=np.asarray(cross_track_errors, dtype=np.float32),
        control_curvature_degrees=np.asarray(curvature_degrees, dtype=np.float32),
        control_constraint_indices=np.asarray(constraint_indices, dtype=np.int32),
        control_constraint_positions_xy=np.asarray(constraint_positions, dtype=np.float32),
        control_constraint_positions_world_xy=(
            np.asarray(constraint_positions, dtype=np.float32)
            + original_trajectory.origin_xy[None, :] * args.path_scale
        ).astype(np.float32),
        control_constraint_distances=np.asarray(constraint_distances, dtype=np.float32),
        control_arrived_flags=np.asarray(arrived_flags, dtype=np.bool_),
        control_safety_reasons=np.asarray(safety_reasons, dtype="U32"),
        control_static_clearances=np.asarray(static_clearances, dtype=np.float32),
        control_safety_heading_offsets_degrees=np.asarray(safety_heading_offsets, dtype=np.float32),
        control_safety_speed_scales=np.asarray(safety_speed_scales, dtype=np.float32),
        control_navigation_speed_scales=np.asarray(navigation_speed_scales, dtype=np.float32),
        control_measured_root_velocities_xy=np.asarray(measured_root_velocities, dtype=np.float32),
        path_constraint_keypoint_indices=(
            closed_loop_controller.constraint_indices
            if closed_loop_controller is not None
            else np.asarray([len(trajectory.times) - 1], dtype=np.int32)
        ),
        path_constraint_keypoint_world_xy=(
            closed_loop_controller.constraint_positions
            + original_trajectory.origin_xy[None, :] * args.path_scale
            if closed_loop_controller is not None
            else trajectory.positions_xy[[-1]].astype(np.float32) * args.path_scale
            + original_trajectory.origin_xy[None, :] * args.path_scale
        ).astype(np.float32),
        path_constraint_keypoint_angles_degrees=(
            closed_loop_controller.constraint_angles
            if closed_loop_controller is not None
            else np.asarray([0.0], dtype=np.float32)
        ),
        root_lock_offsets_xy=root_lock_offsets.astype(np.float32),
        foot_planting_offsets_xy=foot_planting_offsets.astype(np.float32),
        terminal_idle_hold_offsets_xy=terminal_idle_hold_offsets.astype(np.float32),
        terminal_idle_lower_body_indices=terminal_idle_lower_body_indices,
        terminal_idle_upper_body_indices=terminal_idle_upper_body_indices,
        terminal_idle_upper_body_weights=terminal_idle_upper_body_weights,
        path_segment_breakpoint_indices=(
            segment_breakpoints if segment_breakpoints is not None else np.asarray([0, len(trajectory.times) - 1], dtype=np.int32)
        ),
        path_segment_breakpoint_times=(
            trajectory.times[segment_breakpoints].astype(np.float32)
            if segment_breakpoints is not None
            else np.asarray([trajectory.times[0], trajectory.times[-1]], dtype=np.float32)
        ),
        path_segment_breakpoint_world_xy=(
            (
                trajectory.positions_xy[segment_breakpoints]
                if segment_breakpoints is not None
                else trajectory.positions_xy[[0, len(trajectory.times) - 1]]
            ) * args.path_scale
            + original_trajectory.origin_xy[None, :] * args.path_scale
        ).astype(np.float32),
    )

    root_error = np.linalg.norm(qpos_array[:, :2] - sampled_plan["positions_xy"], axis=1)
    raw_root_error = np.linalg.norm(qpos_model[:, :2] - sampled_plan["positions_xy"], axis=1)
    print(f"output: {output}")
    print(f"qpos: {qpos_array.shape}")
    print(f"joint_positions: {joint_positions.shape}")
    print(f"joint_rotations: {joint_rotations.shape}")
    print(
        "official_foot_contacts: "
        + (
            f"enabled=True, source={official_foot_contact_info.get('source')}, "
            f"contact_frames={official_foot_contact_info.get('contact_frames')}"
            if official_foot_contacts is not None
            else f"enabled=False, reason={official_foot_contact_info.get('reason')}"
        )
    )
    print(f"raw_root_path_error_mean: {raw_root_error.mean():.4f} m")
    print(f"raw_root_path_error_max: {raw_root_error.max():.4f} m")
    print(f"root_path_error_mean: {root_error.mean():.4f} m")
    if args.foot_planting:
        print(
            "foot_planting: "
            f"contacts={foot_planting_stats.get('contact_frames', 0)}, "
            f"max_offset={foot_planting_stats.get('max_applied_offset_meters', 0.0):.4f} m, "
            f"mean_contact_foot_speed="
            f"{foot_planting_stats.get('mean_contact_foot_xy_speed_before_mps', 0.0):.4f}"
            f"->{foot_planting_stats.get('mean_contact_foot_xy_speed_after_mps', 0.0):.4f} m/s"
        )
    print(f"root_path_error_max: {root_error.max():.4f} m")
    print(f"cross_track_error_mean: {np.asarray(cross_track_errors).mean():.4f} m")
    print(f"cross_track_error_max: {np.asarray(cross_track_errors).max():.4f} m")
    print("motionbricks_path_inference_ok: True")


if __name__ == "__main__":
    main()
