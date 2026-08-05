import argparse
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


class DecoderOnnxWrapper(torch.nn.Module):
    """Tensor-only MotionBricks pose decoder interface for ONNX export."""

    def __init__(self, pose_net):
        super().__init__()
        self.quantizer = pose_net.quantizer
        self.decoder = pose_net.decoder

    def forward(
        self,
        pose_tokens,
        root_condition,
        target_pose_condition,
        has_target_pose,
        token_mask,
    ):
        quantized = self.quantizer.dequantize(
            pose_tokens, use_overall_indices=False
        )
        quantized = quantized.permute(0, 2, 1).contiguous()
        decoded = self.decoder(
            quantized,
            external_cond=root_condition,
            target_cond=target_pose_condition,
            has_target_cond=has_target_pose,
            token_mask=token_mask,
        )
        return decoded.permute(0, 2, 1)


def load_decoder(repo):
    project_dir = os.path.join(repo, "motionbricks")
    version_dir = os.path.join(project_dir, "out", "motionbricks_vqvae", "version_1")
    config_path = os.path.join(version_dir, "hparams.yaml")
    checkpoint_path = os.path.join(
        version_dir, "checkpoints", "model-step=2000000.ckpt"
    )

    os.chdir(project_dir)
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    from motionbricks.helper.pl_util import load_motion_rep

    conf = OmegaConf.load(config_path)
    motion_rep = load_motion_rep(conf)
    pose_net = instantiate(
        conf.model.pose_vqvae_network,
        motion_rep=motion_rep.dual_rep.local_motion_rep,
    )

    state_dict = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )["state_dict"]
    required_prefixes = ("pose_net.quantizer.", "pose_net.decoder.")
    decoder_state = {
        key.removeprefix("pose_net."): value
        for key, value in state_dict.items()
        if key.startswith(required_prefixes)
    }
    incompatible = pose_net.load_state_dict(decoder_state, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    non_encoder_missing = [
        key for key in incompatible.missing_keys if not key.startswith("encoder.")
    ]
    if unexpected or non_encoder_missing:
        raise RuntimeError(
            f"Decoder weights did not match: unexpected={unexpected}, "
            f"non_encoder_missing={non_encoder_missing}"
        )
    return DecoderOnnxWrapper(pose_net).eval(), pose_net


def make_inputs(pose_net, num_tokens, seed=7):
    generator = torch.Generator().manual_seed(seed)
    batch_size = 1
    num_frames = num_tokens * (2 ** pose_net._down_t)
    num_heads = pose_net._num_heads
    target_dim = pose_net.decoder._target_cond_dim
    root_dim = pose_net.decoder._external_cond_dim

    pose_tokens = torch.randint(
        0,
        pose_net.quantizer.nb_code_per_head,
        [batch_size, num_tokens, num_heads],
        generator=generator,
        dtype=torch.long,
    )
    root_condition = torch.randn(
        [batch_size, num_frames, root_dim], generator=generator
    ) * 0.05
    target_pose_condition = torch.zeros(
        [batch_size, num_frames, target_dim], dtype=torch.float32
    )
    has_target_pose = torch.zeros(
        [batch_size, num_frames], dtype=torch.bool
    )
    has_target_pose[:, 0] = True
    has_target_pose[:, -1] = True
    token_mask = torch.ones(
        [batch_size, num_tokens], dtype=torch.bool
    )
    return (
        pose_tokens,
        root_condition,
        target_pose_condition,
        has_target_pose,
        token_mask,
    )


def validate_with_onnxruntime(model, pose_net, onnx_path, num_tokens):
    inputs = make_inputs(pose_net, num_tokens, seed=17 + num_tokens)
    with torch.inference_mode():
        torch_output = model(*inputs).numpy()

    session = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )
    names = [
        "pose_tokens",
        "root_condition",
        "target_pose_condition",
        "has_target_pose",
        "token_mask",
    ]
    ort_inputs = {name: tensor.numpy() for name, tensor in zip(names, inputs)}
    ort_output = session.run(["decoded_motion"], ort_inputs)[0]
    max_abs_diff = float(np.max(np.abs(torch_output - ort_output)))
    mean_abs_diff = float(np.mean(np.abs(torch_output - ort_output)))
    return torch_output.shape, max_abs_diff, mean_abs_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default=os.path.expanduser("~/projects/motionbricks/GR00T-WholeBodyControl"),
    )
    parser.add_argument(
        "--output",
        default=os.path.expanduser("~/projects/motionbricks/motionbricks_decoder.onnx"),
    )
    args = parser.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    output = os.path.abspath(os.path.expanduser(args.output))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    model, pose_net = load_decoder(repo)
    example_inputs = make_inputs(pose_net, num_tokens=6)

    input_names = [
        "pose_tokens",
        "root_condition",
        "target_pose_condition",
        "has_target_pose",
        "token_mask",
    ]
    dynamic_axes = {
        "pose_tokens": {0: "batch", 1: "tokens"},
        "root_condition": {0: "batch", 1: "frames"},
        "target_pose_condition": {0: "batch", 1: "frames"},
        "has_target_pose": {0: "batch", 1: "frames"},
        "token_mask": {0: "batch", 1: "tokens"},
        "decoded_motion": {0: "batch", 1: "frames"},
    }
    torch.onnx.export(
        model,
        example_inputs,
        output,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=input_names,
        output_names=["decoded_motion"],
        dynamic_axes=dynamic_axes,
    )

    exported = onnx.load(output)
    onnx.checker.check_model(exported)

    print(f"onnx_path: {output}")
    print(f"onnx_size_mb: {os.path.getsize(output) / 1024**2:.1f}")
    print("onnx_checker_ok: True")
    for num_tokens in (6, 8):
        shape, max_diff, mean_diff = validate_with_onnxruntime(
            model, pose_net, output, num_tokens
        )
        print(f"tokens_{num_tokens}_output_shape: {shape}")
        print(f"tokens_{num_tokens}_max_abs_diff: {max_diff:.8f}")
        print(f"tokens_{num_tokens}_mean_abs_diff: {mean_diff:.8f}")
    print("onnxruntime_dynamic_length_ok: True")
    print("onnx_export_ok: True")


if __name__ == "__main__":
    main()
