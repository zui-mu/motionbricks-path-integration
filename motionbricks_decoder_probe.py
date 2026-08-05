import argparse
import os
import sys

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def count_params(module):
    return sum(parameter.numel() for parameter in module.parameters())


def main():
    parser = argparse.ArgumentParser(
        description="Verify that the official MotionBricks VQVAE decoder runs independently."
    )
    parser.add_argument(
        "--repo",
        default=os.path.expanduser("~/projects/motionbricks/GR00T-WholeBodyControl"),
    )
    parser.add_argument("--num-tokens", type=int, default=6)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    project_dir = os.path.join(repo, "motionbricks")
    version_dir = os.path.join(project_dir, "out", "motionbricks_vqvae", "version_1")
    config_path = os.path.join(version_dir, "hparams.yaml")
    checkpoint_path = os.path.join(
        version_dir, "checkpoints", "model-step=2000000.ckpt"
    )

    if not os.path.isfile(config_path) or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError("VQVAE config or checkpoint is missing")

    # Official configs contain paths relative to the motionbricks subproject.
    os.chdir(project_dir)
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    from motionbricks.helper.pl_util import load_motion_rep

    conf = OmegaConf.load(config_path)
    motion_rep = load_motion_rep(conf)
    local_motion_rep = motion_rep.dual_rep.local_motion_rep
    pose_net = instantiate(
        conf.model.pose_vqvae_network, motion_rep=local_motion_rep
    )

    # Load tensors only. This avoids Python pickle object execution.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    state_dict = checkpoint["state_dict"]

    # Only the codebook (quantizer) and decoder are required for token decoding.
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

    device = torch.device(args.device)
    pose_net = pose_net.to(device).eval()

    batch_size = 1
    num_heads = pose_net._num_heads
    frames_per_token = 2 ** pose_net._down_t
    num_frames = args.num_tokens * frames_per_token
    codes_per_head = pose_net.quantizer.nb_code_per_head

    # The official inference path uses per-head indices: [B, tokens, 8].
    pose_tokens = torch.zeros(
        [batch_size, args.num_tokens, num_heads], dtype=torch.long, device=device
    )
    external_root_condition = torch.zeros(
        [batch_size, num_frames, 2], dtype=torch.float32, device=device
    )
    token_mask = torch.ones(
        [batch_size, args.num_tokens], dtype=torch.bool, device=device
    )

    with torch.inference_mode():
        decoded = pose_net.forward_decoder(
            pose_tokens,
            target_cond=None,
            has_target_cond=None,
            external_cond=external_root_condition,
            use_overall_indices=False,
            token_mask=token_mask,
        )["recon_state"]

    print(f"repo: {repo}")
    print(f"device: {device}")
    print(f"torch: {torch.__version__}")
    print(f"checkpoint_size_mb: {os.path.getsize(checkpoint_path) / 1024**2:.1f}")
    print(f"num_heads: {num_heads}")
    print(f"codes_per_head: {codes_per_head}")
    print(f"frames_per_token: {frames_per_token}")
    print(f"loaded_decoder_tensors: {len(decoder_state)}")
    print(f"decoder_params: {count_params(pose_net.decoder):,}")
    print(f"token_input_shape: {tuple(pose_tokens.shape)}")
    print(f"root_condition_shape: {tuple(external_root_condition.shape)}")
    print(f"decoded_output_shape: {tuple(decoded.shape)}")
    print(f"decoded_all_finite: {bool(torch.isfinite(decoded).all())}")
    print(f"decoded_abs_mean: {decoded.abs().mean().item():.6f}")
    print("encoder_called: False")
    print("decoder_minimal_ok: True")


if __name__ == "__main__":
    main()
