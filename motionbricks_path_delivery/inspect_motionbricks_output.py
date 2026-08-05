"""Validate a generated MotionBricks path-animation NPZ without Blender."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz")
    args = parser.parse_args()
    source = Path(args.npz).expanduser().resolve()
    with np.load(source, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        qpos = data["qpos"]
        positions = data["joint_positions"]
        rotations = data["joint_rotations"]
        names = data["joint_names"]
        parents = data["joint_parents"]
        planned = data["planned_positions_xy"]
        closed_loop_errors = data["control_cross_track_errors"] if "control_cross_track_errors" in data else None
        control_states = data["control_states"] if "control_states" in data else None

        errors = []
        if metadata.get("format") != "motionbricks-path-animation-v1":
            errors.append("wrong format identifier")
        if qpos.ndim != 2 or qpos.shape[1] != 36:
            errors.append(f"qpos has unexpected shape {qpos.shape}")
        if positions.shape != (len(qpos), len(names), 3):
            errors.append(f"joint_positions has unexpected shape {positions.shape}")
        if rotations.shape != (len(qpos), len(names), 3, 3):
            errors.append(f"joint_rotations has unexpected shape {rotations.shape}")
        if parents.shape != (len(names),):
            errors.append(f"joint_parents has unexpected shape {parents.shape}")
        for label, array in (("qpos", qpos), ("joint_positions", positions), ("joint_rotations", rotations)):
            if not np.isfinite(array).all():
                errors.append(f"{label} contains NaN or infinity")

        orthogonality = np.matmul(rotations, np.swapaxes(rotations, -1, -2))
        identity_error = np.max(np.abs(orthogonality - np.eye(3, dtype=np.float32)))
        determinant_error = np.max(np.abs(np.linalg.det(rotations) - 1.0))
        root_path_error = np.linalg.norm(qpos[:, :2] - planned, axis=1)

        print(f"file: {source}")
        print(f"format: {metadata.get('format')}")
        print(f"official_model_chain: {metadata.get('official_model_chain')}")
        print(f"qpos: {qpos.shape}")
        print(f"joint_positions: {positions.shape}")
        print(f"joint_rotations: {rotations.shape}")
        print(f"rotation_orthogonality_max_error: {identity_error:.7f}")
        print(f"rotation_determinant_max_error: {determinant_error:.7f}")
        print(f"root_path_error_mean: {root_path_error.mean():.4f} m")
        print(f"root_path_error_max: {root_path_error.max():.4f} m")
        print(f"closed_loop_path_control: {metadata.get('closed_loop_path_control', False)}")
        if closed_loop_errors is not None:
            print(f"cross_track_error_mean: {closed_loop_errors.mean():.4f} m")
            print(f"cross_track_error_max: {closed_loop_errors.max():.4f} m")
        if control_states is not None:
            states = ", ".join(sorted(set(str(item) for item in control_states)))
            print(f"control_states: {states}")
        if errors:
            raise SystemExit("validation failed: " + "; ".join(errors))
        print("motionbricks_output_valid: True")


if __name__ == "__main__":
    main()
