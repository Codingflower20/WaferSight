import argparse
import os
import numpy as np
import matplotlib.pyplot as plt


def generate_comparisons(noisy_dir, gt_dir, ai_dir, out_dir, limit=None):
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(ai_dir) if f.endswith('.npy'))
    if limit:
        files = files[:limit]
    total = len(files)
    print(f"Generating {total} comparisons from {ai_dir}...\n")

    for i, f in enumerate(files, 1):
        print(f"Processing {i}/{total}...", end="\r")

        noisy_path = os.path.join(noisy_dir, f)
        gt_path = os.path.join(gt_dir, f)
        ai_path = os.path.join(ai_dir, f)

        if not (os.path.exists(noisy_path) and os.path.exists(gt_path)):
            continue

        noisy_arr = np.clip(np.squeeze(np.load(noisy_path)), 0.0, 1.0)
        gt_arr = np.clip(np.squeeze(np.load(gt_path)), 0.0, 1.0)
        ai_arr = np.clip(np.squeeze(np.load(ai_path)), 0.0, 1.0)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(noisy_arr, cmap='gray')
        axes[0].set_title(f'Noisy LR Input ({noisy_arr.shape[0]}x{noisy_arr.shape[1]})')
        axes[0].axis('off')
        axes[1].imshow(ai_arr, cmap='gray')
        axes[1].set_title(f'GridGuard AI ({ai_arr.shape[0]}x{ai_arr.shape[1]})')
        axes[1].axis('off')
        axes[2].imshow(gt_arr, cmap='gray')
        axes[2].set_title(f'Clean Ground Truth ({gt_arr.shape[0]}x{gt_arr.shape[1]})')
        axes[2].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f.replace('.npy', '.png')),
                    bbox_inches='tight', dpi=150)
        plt.close()

    print(f"\nDone. Output in '{out_dir}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--noisy_dir', default='sample_data/train/NoisyLR')
    parser.add_argument('--gt_dir', default='sample_data/train/GT')
    parser.add_argument('--ai_dir', default='test_output')
    parser.add_argument('--out_dir', default='comparisons')
    parser.add_argument('--limit', type=int, default=None,
                        help='Only process first N files (for quick previews)')
    args = parser.parse_args()
    generate_comparisons(args.noisy_dir, args.gt_dir, args.ai_dir,
                         args.out_dir, args.limit)