"""
Inference script.

Contract (per KLA problem statement):
  - Accepts input directory and output directory as arguments.
  - Loads every .npy in input_dir, restores, writes to output_dir with the
    same filename.
  - Output .npy files are float32, shape (H, W), clipped to [0, 1].
  - Also writes a .png preview alongside each .npy for human review.
  - Handles both 128x128 -> 256x256 and 256x256 -> 512x512 scale factors.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from src.models.gridguard import GridGuardNet


def _load_state(model, weights_path, device):
    state = torch.load(weights_path, map_location=device, weights_only=True)
    state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def tta_forward(model, x, n_passes=1):
    """Test-time augmentation via rotations and flips."""
    if n_passes == 1:
        return model(x)
    outputs = []
    for k in range(4):
        xr = torch.rot90(x, k, dims=(-2, -1))
        yr = model(xr)
        outputs.append(torch.rot90(yr, -k, dims=(-2, -1)))
    if n_passes == 8:
        xf = torch.flip(x, dims=(-1,))
        for k in range(4):
            xr = torch.rot90(xf, k, dims=(-2, -1))
            yr = model(xr)
            y = torch.rot90(yr, -k, dims=(-2, -1))
            outputs.append(torch.flip(y, dims=(-1,)))
    return torch.stack(outputs, dim=0).mean(dim=0)


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    os.makedirs(args.output_dir, exist_ok=True)

    model = GridGuardNet(in_c=1, out_c=1).to(device)
    _load_state(model, args.weights, device)
    model.eval()

    if args.compile and device.type == 'cuda':
        model = torch.compile(model, mode='reduce-overhead')

    files = sorted(f for f in os.listdir(args.input_dir) if f.endswith('.npy'))
    print(f"Running inference on {len(files)} files. TTA={args.tta}. Device={device}")

    t0 = time.time()
    with torch.no_grad():
        for filename in files:
            filepath = os.path.join(args.input_dir, filename)
            arr = np.load(filepath).astype(np.float32)
            if arr.ndim == 2:
                arr = arr[None, None, :, :]
            elif arr.ndim == 3:
                arr = arr[None, :, :, :]
            noisy = torch.from_numpy(arr).to(device)

            if device.type == 'cuda':
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    restored = tta_forward(model, noisy, n_passes=args.tta)
                restored = restored.float()
            else:
                restored = tta_forward(model, noisy, n_passes=args.tta)

            restored = torch.clamp(restored, 0.0, 1.0)
            out_arr = restored.squeeze().cpu().numpy().astype(np.float32)

            # Contract asserts.
            assert out_arr.dtype == np.float32, f"Bad dtype: {out_arr.dtype}"
            assert out_arr.ndim == 2, f"Bad shape (expected (H,W)): {out_arr.shape}"
            assert 0.0 <= out_arr.min() and out_arr.max() <= 1.0, \
                f"Out-of-range: [{out_arr.min()}, {out_arr.max()}]"

            out_npy = os.path.join(args.output_dir, filename)
            np.save(out_npy, out_arr)
            preview = (out_arr * 255.0).astype(np.uint8)
            Image.fromarray(preview, mode='L').save(out_npy.replace('.npy', '.png'))

    total_s = time.time() - t0
    per_img_ms = 1000.0 * total_s / max(1, len(files))
    print(f"Done in {total_s:.2f}s ({per_img_ms:.1f} ms/image, TTA={args.tta}).")
    print(f"Output saved to {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--tta', type=int, default=1, choices=[1, 4, 8])
    parser.add_argument('--no_compile', action='store_true')
    args = parser.parse_args()
    args.compile = not args.no_compile
    main(args)