# MotionBricks Decoder Verification and Delivery

## Conclusion

The pose VQVAE decoder can run independently from the official interactive
demo, MuJoCo, keyboard input, the encoder, and the root/pose token-generation
models. It was exported to ONNX and verified with ONNX Runtime on CPU.

This does **not** mean that a `.ckpt` alone accepts raw key poses and paths.
The decoder still expects upstream pose tokens plus processed conditioning
features.

## Deliverable files

- `motionbricks_decoder.onnx`: independent ONNX decoder, about 47.5 MiB.
- `run_motionbricks_decoder_onnx.py`: minimal ONNX Runtime example.
- `motionbricks_decoder_probe.py`: PyTorch-only decoder verification.
- `motionbricks_decoder_export_onnx.py`: reproducible export and comparison.

The official downloaded repository was not modified. The probe/export scripts
are separate files.

## ONNX interface

| Name | dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `pose_tokens` | int64 | `[B, N, 8]` | Eight codebook indices per motion token; each value is 0-9. |
| `root_condition` | float32 | `[B, 4N, 2]` | Dense processed root/path condition for every output frame. |
| `target_pose_condition` | float32 | `[B, 4N, 304]` | Processed key-pose condition for every output frame. |
| `has_target_pose` | bool | `[B, 4N]` | Marks frames where key-pose constraints apply. |
| `token_mask` | bool | `[B, N]` | Marks valid motion tokens. |
| `decoded_motion` | float32 | `[B, 4N, 413]` | Normalized MotionBricks local motion representation. |

`B` is batch size and `N` is token count. One token decodes to four frames.
MotionBricks runs at 30 FPS, so six tokens produce 24 frames (0.8 seconds).

## Verified results

- PyTorch GPU decoder: passed, output `[1, 24, 413]`.
- PyTorch CPU decoder: passed, output `[1, 24, 413]`.
- ONNX checker: passed.
- ONNX Runtime, 6 tokens: output `[1, 24, 413]`; max absolute difference
  from PyTorch `0.00003621`.
- ONNX Runtime, 8 tokens: output `[1, 32, 413]`; max absolute difference
  from PyTorch `0.00001433`.

## Run without the official repository

Requirements: Python 3.10 or 3.11 and the two packages below.

```bash
python -m pip install numpy onnxruntime
python run_motionbricks_decoder_onnx.py
```

Expected final line:

```text
onnx_inference_ok: True
```

## Integration work still required

The downstream project must define where `pose_tokens` come from and how its
raw key poses/path are converted into MotionBricks' normalized 304-D and 2-D
conditions. The ONNX output is also a normalized 413-D representation, not
robot joint commands. It must be converted to the target project's animation
or robot-control format.

Before integration, confirm these three contracts with the downstream project:

1. Does it already produce MotionBricks-compatible pose tokens `[B, N, 8]`?
2. What are the exact raw key-pose and path formats?
3. What output format is required: G1 joint rotations, visualization motion,
   or real-robot control commands?
