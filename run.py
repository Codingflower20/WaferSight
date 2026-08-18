#!/usr/bin/env python
"""
GridGuardNet inference entrypoint.

KLA submission specification:
    python run.py <input-dir> <output-dir>

Reads all .npy files from <input-dir>, restores each one, and writes a
.npy file with the same filename to <output-dir>.

Output contract (per KLA rubric):
  - Grayscale array with shape (H, W)
  - dtype float32
  - Values in [0, 1] with no NaN or Inf
  - Correct target resolution (2x input dimensions)
  - Same filename as input

Runs on NVIDIA GPU when available (H100/H200 optimized: bf16 autocast, TF32
matmul, cudnn benchmark). Falls back to CPU. No internet required. No API
keys. No manual configuration.
"""
import os
import sys
import time

import numpy as np
import torch

# Make sibling `models` package importable regardless of cwd.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from models.gridguard import GridGuardNet


WEIGHTS_PATH = os.path.join(_THIS_DIR, "models", "model_best.pt")


def _configure_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
    return device


def _load_model(device):
    model = GridGuardNet(in_c=1, out_c=1).to(device)
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found at {WEIGHTS_PATH}. "
            "Ensure models/model_best.pt is present."
        )
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    # Strip torch.compile wrapper prefix if the checkpoint was saved from a
    # compiled model.
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _to_nchw(arr):
    """Normalize any incoming .npy shape to (1, 1, H, W) float32."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        # (H, W)
        arr = arr[None, None, :, :]
    elif arr.ndim == 3:
        # (H, W, 1) or (1, H, W)
        if arr.shape[-1] == 1:
            arr = arr[:, :, 0][None, None, :, :]
        elif arr.shape[0] == 1:
            arr = arr[None, :, :, :]
        else:
            # Unexpected 3D; take first channel.
            arr = arr[0][None, None, :, :]
    elif arr.ndim == 4:
        # (1, 1, H, W)
        pass
    else:
        raise ValueError(f"Unsupported input ndim={arr.ndim}, shape={arr.shape}")
    return arr


def _sanitize_output(t: torch.Tensor) -> np.ndarray:
    """Enforce the output contract: (H, W) float32, in [0, 1], no NaN/Inf."""
    # Move to CPU, drop batch/channel dims.
    a = t.detach().float().cpu().numpy()
    a = np.squeeze(a)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"Post-squeeze ndim={a.ndim}, shape={a.shape}. Expected 2.")

    # Guard against NaN / Inf from any numerical edge case.
    a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    a = np.clip(a, 0.0, 1.0)
    return a.astype(np.float32)


def restore_directory(input_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    device = _configure_device()
    model = _load_model(device)

    files = sorted(f for f in os.listdir(input_dir) if f.endswith(".npy"))
    n_files = len(files)
    if n_files == 0:
        print(f"No .npy files found in {input_dir}.")
        return

    print(f"Device: {device}")
    print(f"Restoring {n_files} files from {input_dir} -> {output_dir}")

    t_start = time.time()
    with torch.no_grad():
        for i, filename in enumerate(files, 1):
            in_path = os.path.join(input_dir, filename)
            out_path = os.path.join(output_dir, filename)

            arr = np.load(in_path)
            x_nchw = _to_nchw(arr)
            x = torch.from_numpy(x_nchw).to(device, non_blocking=True)

            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y = model(x)
                y = y.float()
            else:
                y = model(x)

            out = _sanitize_output(y)

            # Final contract asserts (fail loudly rather than write bad data).
            assert out.dtype == np.float32, f"Bad dtype: {out.dtype}"
            assert out.ndim == 2, f"Bad ndim: {out.ndim}"
            assert not np.isnan(out).any(), "NaN in output"
            assert not np.isinf(out).any(), "Inf in output"
            assert out.min() >= 0.0 and out.max() <= 1.0, \
                f"Out of range: [{out.min()}, {out.max()}]"

            np.save(out_path, out)

            if i % 100 == 0 or i == n_files:
                elapsed = time.time() - t_start
                rate = i / elapsed if elapsed > 0 else 0
                print(f"  [{i}/{n_files}] {rate:.1f} img/s")

    total = time.time() - t_start
    per_img_ms = 1000.0 * total / n_files
    print(f"Done. {n_files} images in {total:.2f}s ({per_img_ms:.1f} ms/image).")


def main():
    if len(sys.argv) != 3:
        print("Usage: python run.py <input-dir> <output-dir>")
        sys.exit(1)
    input_dir = sys.argv[1]
    output_dir = sys.argv[2]
    if not os.path.isdir(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        sys.exit(1)
    restore_directory(input_dir, output_dir)


if __name__ == "__main__":
    main()