# WaferSight

**Denoise.Upscale.Deploy**

A lightweight (712,140 parameter) deep learning model for joint restoration and 2× super-resolution of grayscale semiconductor inspection images. Removes speckle noise, additive Gaussian noise, and 2× spatial downsampling in a single forward pass.

**KLA Challenge — SEMICON India Hackathon 2026**

---

## Results

| Metric | Bicubic Baseline | WaferSight | Δ |
|:---|:---:|:---:|:---:|
| **PSNR (dB)** | 22.85 | **27.34** | **+4.46 dB** |
| **SSIM** | 0.524 | **0.726** | **+38.6%** |
| **LPIPS ↓** | 0.466 | **0.362** | **−22.3%** |
| **Latency (H200)** | ~0.5 ms | **11.1 ms** | — |
| **Parameters** | — | **712,140** | 96% of 740k budget |

Evaluated on 320 held-out validation images (seed 42 split).

---

## Visual Results

### Example 1

![Comparison 1 — Noisy | WaferSight | Ground Truth](Docs/000018.png)

### Example 2

![Comparison 2 — Noisy | WaferSight | Ground Truth](Docs/000032.png)

### Example 3

![Comparison 3 — Noisy | WaferSight | Ground Truth](Docs/000035.png)


---
```
## Repository Structure
WaferSight/
├── run.py # KLA evaluator entrypoint
├── requirements.txt # Dependencies (torch + numpy only)
├── README.md # This file
├── models/
│ ├── init.py
│ ├── gridguard.py # Model architecture (GridGuardNet)
│ ├── model_best.pt # Shipped trained weights (2.8 MB)
│ └── model_final.pt # Final-epoch checkpoint (backup)
├── src/
│ └── utils/
│ └── dataset.py # Data loading and augmentation
└── Docs/
      ├── Test_NoisyLR
      ├── comparison_1.png
      └── comparison_2.png
```

---

## Setup

**Requirements:** Python 3.10+, NVIDIA GPU with CUDA 12.1+ (optional — falls back to CPU).

```bash
# 1. Clone the repository
git clone https://github.com/Codingflower20/WaferSight.git
cd WaferSight

# 2. Create a fresh virtual environment
python3 -m venv venv
source venv/bin/activate       # Linux/macOS
# or: venv\Scripts\activate    # Windows

# 3. Install dependencies (only torch + numpy)
pip install -r requirements.txt
```

**No internet needed at runtime.** All model weights are included in the repository. No API keys, no external downloads, no manual configuration.

---

## Running Inference (KLA Evaluator Command)

```bash
python run.py <input-dir> <output-dir>
```

**Example:**

```bash
python run.py ./test_input ./test_output
```

The script:

1. Reads every `.npy` file from `<input-dir>`
2. Creates `<output-dir>` if it does not exist
3. Restores each image using GridGuardNet
4. Writes one restored `.npy` file per input with the same filename
5. Prints progress every 100 files and final throughput

---

## Output Contract

Every output file is guaranteed:

- **Shape:** `(H, W)` — 2× the input spatial dimensions
- **Dtype:** `float32`
- **Values:** in `[0, 1]`
- **No NaN or Inf** (defensive sanitization applied before writing)

Contract violations raise an `AssertionError` before the file is written — bad data is never produced silently.

**Supported input shapes:** `(H, W)`, `(H, W, 1)`, `(1, H, W)`, or `(1, 1, H, W)`.
**Supported scale factors:** `128×128 → 256×256` and `256×256 → 512×512` (both handled by the same script).

---

## Verification

We tested the submission end-to-end using KLA's exact evaluation flow:

```bash
# Fresh clone (simulates KLA's clean environment)
git clone https://github.com/Codingflower20/WaferSight.git
cd WaferSight

# Fresh virtual environment
python3 -m venv fresh_venv
source fresh_venv/bin/activate
pip install -r requirements.txt

# Run inference on test images
python run.py test_input test_output
```

**Result:** 400 images processed, all outputs pass the contract check. Ready for evaluation.

---

## Architecture

**Multi-branch parallel restoration with global bicubic skip.**

- **Input Conv 3×3** → GroupNorm
- **Three parallel branches** (all operating at input resolution):
  - Texture branch — 6× NAFBlock (Restormer-family SimpleGate)
  - Global branch — 2× MDTA channel-attention (O(C²) memory)
  - Edge branch — 4× reflect-padded conv block
- **Fusion** — Concatenate + 1×1 conv
- **Reconstruction** — 3× NAFBlock
- **Upsample** — PixelShuffle 2×
- **Output** — Add to global bicubic residual base

The network learns only the **correction** on top of a classical bicubic upsample — not the full input-to-output mapping. This is why 712,140 parameters go much further than they would otherwise.

---

## Training

- **Framework:** PyTorch 2.1+
- **Precision:** bf16 autocast + TF32 matmul + `torch.compile`
- **Optimizer:** AdamW, cosine LR schedule from 2e-4 to 1e-6
- **Loss:** Two-stage curriculum
  - Stage 1: Charbonnier pixel loss only
  - Warmup: Linear blend of composite loss over 8 epochs
  - Stage 2: 0.25 · Charbonnier + 0.30 · MS-SSIM + 0.80 · LPIPS + 0.60 · log-Sobel edge + 0.15 · FFT magnitude L1
- **Data augmentation:** H/V flips, 90° rotations, fixed seed 42
- **Training time:** ~25 minutes on NVIDIA H200

---

## Hardware & Runtime

| | |
|:---|:---|
| **Inference latency (H200)** | 11.1 ms/image (measured) |
| **Inference latency (H100)** | 15–20 ms/image (projected) |
| **CPU fallback** | ~340 ms/image (functional) |
| **Peak GPU memory** | < 1 GB at batch 1 |
| **Model size on disk** | 2.8 MB |

---

## Innovation Highlights

1. **Gradient-preserving eval-only clamping.** Most restoration models clamp outputs to `[0,1]` during training, which zeroes gradients on speckle-noisy pixels. We clamp only at inference — gradients flow freely during training.

2. **Two-stage curriculum with linear warmup.** Prevents gradient shock at the pixel-loss to composite-loss transition.

3. **Multi-branch specialization.** Three parallel branches (texture / global / edge) instead of one monolithic backbone.

4. **Documented perception–distortion trade-off.** We tested a perceptual-heavy fine-tune, measured `+0.012 LPIPS` for `−1.24 dB PSNR`, and shipped the fidelity-favoring checkpoint. Engineering judgment, not blind metric-chasing.

---

## References

1. Chen, L. et al. *Simple Baselines for Image Restoration* (NAFNet). ECCV 2022.
2. Zamir, S. W. et al. *Restormer: Efficient Transformer for High-Resolution Image Restoration.* CVPR 2022.
3. Zhai, L. et al. *A Comprehensive Review of Deep Learning-Based Real-World Image Restoration.* IEEE Access, vol. 11, 2023.
4. Monga, V., Li, Y., Eldar, Y. *Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing.* IEEE SPM, 2021.
5. Zhang, R. et al. *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric* (LPIPS). CVPR 2018.

---

## Team

**Team WaferSight**
Jaypee Institute of Information Technology

- **Ojaswini Sharma** — Modelling & Testing (Team Lead)
- **Prakhar Sharma** — Data & Training
- **Utkarsh Gupta** — Documentation

Ojaswinii2005@gmail.com
[github.com/Codingflower20/WaferSight](https://github.com/Codingflower20/WaferSight)
