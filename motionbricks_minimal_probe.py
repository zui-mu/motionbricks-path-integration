import argparse
import os
from types import SimpleNamespace

import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default=os.path.expanduser("~/projects/motionbricks/GR00T-WholeBodyControl"),
        help="Path to the GR00T-WholeBodyControl repo inside WSL.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    repo = os.path.abspath(os.path.expanduser(args.repo))
    motionbricks_dir = os.path.join(repo, "motionbricks")
    result_dir = os.path.join(motionbricks_dir, "out")
    data_root = os.path.join(motionbricks_dir, "datasets")

    # MotionBricks configs store several paths relative to the motionbricks
    # subproject directory, for example out/.../skeleton/joints.p.
    os.chdir(motionbricks_dir)

    from motionbricks.exp_setup.experiment import test
    from motionbricks.motion_backbone.inference.motion_inference import motion_inference
    from motionbricks.helper.data_training_util import extract_feature_from_motion_rep

    test_args = SimpleNamespace(
        result_dir=result_dir,
        data_root=data_root,
        explicit_dataset_folder=None,
        EXP=None,
        return_model_configs=True,
        return_dataloader=False,
    )

    print(f"repo: {repo}")
    print(f"result_dir: {result_dir}")
    print(f"device: {args.device}")
    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")

    models, confs = test(test_args)

    for model_name in ["pose", "root"]:
        ckpt_path = confs[model_name].ckpt_path
        print(f"{model_name}_ckpt: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=args.device)
        models[model_name].load_state_dict(ckpt["state_dict"])
        models[model_name].eval()
        print(f"{model_name}_params: {count_params(models[model_name]):,}")

    inferencer = motion_inference(models, models["pose"].args, device=args.device).eval()

    batch_size = 1
    num_frames = 8
    device = torch.device(args.device)

    full_local_dim = len(inferencer.local_motion_rep.indices["all"])
    dummy_full_local = torch.zeros([batch_size, num_frames, full_local_dim], device=device)
    local_poses = extract_feature_from_motion_rep(
        dummy_full_local,
        inferencer.local_motion_rep,
        inferencer.EXTERNAL_POSE_FEATURE_MODE,
    )

    global_root_values = torch.zeros([batch_size, num_frames, 5], device=device)
    local_root_values = torch.zeros([batch_size, num_frames, 4], device=device)
    has_global_root_values = torch.ones([batch_size, num_frames], dtype=torch.bool, device=device)
    has_local_root_values = torch.ones([batch_size, num_frames], dtype=torch.bool, device=device)
    has_local_poses = torch.ones([batch_size, num_frames], dtype=torch.bool, device=device)

    with torch.no_grad():
        pred_global_poses, pred_num_tokens = inferencer.predict(
            global_root_values=global_root_values,
            has_global_root_values=has_global_root_values,
            local_root_values=local_root_values,
            has_local_root_values=has_local_root_values,
            local_poses=local_poses,
            has_local_poses=has_local_poses,
            num_tokens=None,
        )

    print(f"local_poses_input_shape: {tuple(local_poses.shape)}")
    print(f"pred_global_poses_shape: {tuple(pred_global_poses.shape)}")
    print(f"pred_num_tokens: {pred_num_tokens.detach().cpu().tolist()}")
    print("minimal_inference_ok: True")


if __name__ == "__main__":
    main()
