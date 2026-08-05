import argparse
import os

import numpy as np
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(
        description="Run the exported MotionBricks pose decoder with ONNX Runtime."
    )
    parser.add_argument(
        "--model",
        default=os.path.join(os.path.dirname(__file__), "motionbricks_decoder.onnx"),
    )
    parser.add_argument("--num-tokens", type=int, default=6)
    args = parser.parse_args()

    if args.num_tokens < 1:
        raise ValueError("--num-tokens must be positive")

    rng = np.random.default_rng(7)
    batch_size = 1
    num_heads = 8
    frames_per_token = 4
    num_frames = args.num_tokens * frames_per_token

    session = ort.InferenceSession(
        os.path.abspath(args.model), providers=["CPUExecutionProvider"]
    )
    model_inputs = {model_input.name: model_input for model_input in session.get_inputs()}
    target_pose_dim = int(model_inputs["target_pose_condition"].shape[2])

    # Replace these example arrays with data supplied by the real project.
    inputs = {
        "pose_tokens": rng.integers(
            0, 10, size=(batch_size, args.num_tokens, num_heads), dtype=np.int64
        ),
        "root_condition": np.zeros((batch_size, num_frames, 2), dtype=np.float32),
        "target_pose_condition": np.zeros(
            (batch_size, num_frames, target_pose_dim), dtype=np.float32
        ),
        "has_target_pose": np.zeros((batch_size, num_frames), dtype=np.bool_),
        "token_mask": np.ones((batch_size, args.num_tokens), dtype=np.bool_),
    }
    inputs["has_target_pose"][:, 0] = True
    inputs["has_target_pose"][:, -1] = True

    decoded_motion = session.run(["decoded_motion"], inputs)[0]

    print(f"model: {os.path.abspath(args.model)}")
    for name, value in inputs.items():
        print(f"{name}: shape={value.shape}, dtype={value.dtype}")
    print(
        f"decoded_motion: shape={decoded_motion.shape}, "
        f"dtype={decoded_motion.dtype}"
    )
    print(f"decoded_all_finite: {bool(np.isfinite(decoded_motion).all())}")
    print("onnx_inference_ok: True")


if __name__ == "__main__":
    main()
