"""
Standalone evaluation script.

Computes PSNR, SSIM, LPIPS between predicted and ground-truth .npy files.
Reports mean and standard deviation across the test set.

Usage:
    python evaluate.py --pred_dir ./test_output --gt_dir sample_data/test/GT
"""
import argparse
import os

import numpy as np
import torch
import lpips
from piq import psnr, ssim


def _load_npy(path):
    a = np.load(path).astype(np.float32)
    if a.ndim == 2:
        a = a[None, :, :]
    return a


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    lpips_model = lpips.LPIPS(net='vgg').to(device).eval()
    for p in lpips_model.parameters():
        p.requires_grad = False

    pred_files = sorted(f for f in os.listdir(args.pred_dir) if f.endswith('.npy'))

    psnr_vals, ssim_vals, lpips_vals = [], [], []
    for f in pred_files:
        pred_p = os.path.join(args.pred_dir, f)
        gt_p = os.path.join(args.gt_dir, f)
        if not os.path.exists(gt_p):
            print(f"Missing GT for {f}, skipping.")
            continue

        pred = _load_npy(pred_p)
        gt = _load_npy(gt_p)
        pred = torch.from_numpy(pred).unsqueeze(0).to(device).clamp(0, 1)
        gt = torch.from_numpy(gt).unsqueeze(0).to(device).clamp(0, 1)

        with torch.no_grad():
            p_val = psnr(pred, gt, data_range=1.0).item()
            s_val = ssim(pred, gt, data_range=1.0).item()
            pred3 = pred.repeat(1, 3, 1, 1) * 2.0 - 1.0
            gt3 = gt.repeat(1, 3, 1, 1) * 2.0 - 1.0
            l_val = lpips_model(pred3, gt3).item()

        psnr_vals.append(p_val)
        ssim_vals.append(s_val)
        lpips_vals.append(l_val)

    print(f"\nEvaluated on {len(psnr_vals)} images:")
    print(f"  PSNR:  {np.mean(psnr_vals):.3f} +/- {np.std(psnr_vals):.3f}")
    print(f"  SSIM:  {np.mean(ssim_vals):.4f} +/- {np.std(ssim_vals):.4f}")
    print(f"  LPIPS: {np.mean(lpips_vals):.4f} +/- {np.std(lpips_vals):.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_dir', type=str, required=True)
    parser.add_argument('--gt_dir', type=str, required=True)
    args = parser.parse_args()
    main(args)