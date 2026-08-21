import os
import numpy as np
from PIL import Image

def load_any_format(path, target_size=(256, 256)):
    # If the file is a numpy array, convert it to a PIL Image
    if path.endswith('.npy'):
        try:
            arr = np.load(path)
            if arr.ndim == 3:
                arr = arr.squeeze(0) # Remove channel dimension if (1, H, W)
            # Scale float values [0, 1] up to [0, 255] for standard image viewing
            arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr).convert('L')
        except ValueError:
            # Fallback: If it's actually a PNG masquerading as a .npy file
            img = Image.open(path).convert('L')
    else:
        img = Image.open(path).convert('L')
        
    # Resize to 256x256 so the Noisy inputs match the Upscaled outputs
    return img.resize(target_size, Image.NEAREST)

out_dir = "test_output"
noisy_dir = "sample_data/NoisyLR"
gt_dir = "sample_data/CleanGT"

for file in os.listdir(out_dir):
    out_path = os.path.join(out_dir, file)
    noisy_path = os.path.join(noisy_dir, file)
    gt_path = os.path.join(gt_dir, file)

    if not os.path.exists(noisy_path) or not os.path.exists(gt_path):
        continue

    img_out = load_any_format(out_path)
    img_noisy = load_any_format(noisy_path)
    img_gt = load_any_format(gt_path)

    # Stitch the images side-by-side
    combined = Image.new('L', (256 * 3, 256))
    combined.paste(img_noisy, (0, 0))         # Left: Noisy
    combined.paste(img_out, (256, 0))         # Middle: Restored
    combined.paste(img_gt, (512, 0))          # Right: Ground Truth

    # Save as standard PNG
    save_name = file.replace('.npy', '.png')
    combined.save(f"visualize_{save_name}")
    print(f"Generated visualize_{save_name}")
