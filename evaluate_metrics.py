import os
import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import lpips

def calculate_metrics():
    # 1. Setup Data Paths
    noisy_dir = "sample_data/train/NoisyLR"
    gt_dir = "sample_data/train/GT"
    out_dir = "test_output"
    
    # 2. Initialize the Perceptual LPIPS Network (VGG-based)
    print("Loading Perceptual Evaluation Network...")
    loss_fn_vgg = lpips.LPIPS(net='vgg')
    if torch.cuda.is_available():
        loss_fn_vgg = loss_fn_vgg.cuda()

    files = [f for f in os.listdir(out_dir) if f.endswith('.npy')]
    
    base_psnr, base_ssim, base_lpips, base_mse = [], [], [], []
    ai_psnr, ai_ssim, ai_lpips, ai_mse = [], [], [], []

    print(f"Evaluating {len(files)} matrices for Baseline and AI Refinement...\n")

    for f in files:
        noisy_path = os.path.join(noisy_dir, f)
        gt_path = os.path.join(gt_dir, f)
        out_path = os.path.join(out_dir, f)

        if not (os.path.exists(noisy_path) and os.path.exists(gt_path)):
            continue
            
        # Load numpy arrays and clip them to standard [0, 1] range
        noisy = np.clip(np.squeeze(np.load(noisy_path)), 0.0, 1.0)
        gt = np.clip(np.squeeze(np.load(gt_path)), 0.0, 1.0)
        out = np.clip(np.squeeze(np.load(out_path)), 0.0, 1.0)
        
        # Upscale Noisy baseline to 256x256 using Bicubic interpolation for a fair comparison
        noisy_tensor = torch.from_numpy(noisy).unsqueeze(0).unsqueeze(0)
        noisy_up_tensor = F.interpolate(noisy_tensor, size=(256, 256), mode='bicubic', align_corners=False)
        noisy_up = np.clip(noisy_up_tensor.squeeze().numpy(), 0.0, 1.0)
        
        # A. Calculate Mean Squared Error (MSE)
        base_mse.append(np.mean((noisy_up - gt) ** 2))
        ai_mse.append(np.mean((out - gt) ** 2))
        
        # B. Calculate PSNR & SSIM
        data_range = 1.0
        base_psnr.append(psnr(gt, noisy_up, data_range=data_range))
        ai_psnr.append(psnr(gt, out, data_range=data_range))
        
        base_ssim.append(ssim(gt, noisy_up, data_range=data_range, data_format='spatial'))
        ai_ssim.append(ssim(gt, out, data_range=data_range, data_format='spatial'))
        
        # C. Calculate LPIPS (Requires PyTorch tensors scaled to [-1, 1])
        def format_for_lpips(img_arr):
            t = torch.from_numpy(img_arr).float().unsqueeze(0).unsqueeze(0)
            t = t * 2.0 - 1.0 # Scale [0, 1] to [-1, 1]
            return t.repeat(1, 3, 1, 1) # VGG expects 3 color channels
            
        t_noisy = format_for_lpips(noisy_up)
        t_gt = format_for_lpips(gt)
        t_out = format_for_lpips(out)
        
        if torch.cuda.is_available():
            t_noisy, t_gt, t_out = t_noisy.cuda(), t_gt.cuda(), t_out.cuda()
            
        with torch.no_grad():
            base_lpips.append(loss_fn_vgg(t_noisy, t_gt).item())
            ai_lpips.append(loss_fn_vgg(t_out, t_gt).item())

    # 3. Calculate Final Averages
    avg_base_psnr, avg_ai_psnr = np.mean(base_psnr), np.mean(ai_psnr)
    avg_base_ssim, avg_ai_ssim = np.mean(base_ssim), np.mean(ai_ssim)
    avg_base_lpips, avg_ai_lpips = np.mean(base_lpips), np.mean(ai_lpips)
    
    # 4. Compute Refinement and Deficit Analytics
    gain_psnr = avg_ai_psnr - avg_base_psnr
    gain_ssim = avg_ai_ssim - avg_base_ssim
    noise_scrubbed_pct = ((np.mean(base_mse) - np.mean(ai_mse)) / np.mean(base_mse)) * 100

    gap_ssim = 1.0 - avg_ai_ssim     # Perfect SSIM is 1.0
    gap_lpips = avg_ai_lpips         # Perfect LPIPS is 0.0

    # 5. Print Presentation Report
    print("\n" + "="*55)
    print(" 📊 GRIDGUARD AI: REFINEMENT & DEFICIT REPORT")
    print("="*55)
    
    print("1. PSNR (Peak Signal-to-Noise Ratio) - Higher is better")
    print(f"   - Baseline (Noisy Bicubic) : {avg_base_psnr:.2f} dB")
    print(f"   - GridGuard AI Output      : {avg_ai_psnr:.2f} dB")
    print(f"   -> AI Refinement (Gain)    : +{gain_psnr:.2f} dB\n")
    
    print("2. SSIM (Structural Similarity) - Perfect is 1.0")
    print(f"   - Baseline (Noisy Bicubic) : {avg_base_ssim:.4f}")
    print(f"   - GridGuard AI Output      : {avg_ai_ssim:.4f}")
    print(f"   -> AI Refinement (Gain)    : +{gain_ssim:.4f}")
    print(f"   -> Gap to Perfect (Lack)   : {gap_ssim:.4f} structural error remaining\n")
    
    print("3. LPIPS (Perceptual Error) - Perfect is 0.0")
    print(f"   - Baseline (Noisy Bicubic) : {avg_base_lpips:.4f}")
    print(f"   - GridGuard AI Output      : {avg_ai_lpips:.4f}")
    print(f"   -> AI Refinement (Gain)    : Perceptual error reduced by {avg_base_lpips - avg_ai_lpips:.4f}")
    print(f"   -> Gap to Perfect (Lack)   : {gap_lpips:.4f} perceptual distance remaining\n")
    
    print("4. OVERALL NOISE REDUCTION")
    print(f"   - Total Noise Scrubbed     : {noise_scrubbed_pct:.2f}% of baseline pixel variance removed")
    print("="*55)

if __name__ == '__main__':
    calculate_metrics()