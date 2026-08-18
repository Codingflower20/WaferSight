# GridGuardNet — AI-Based Restoration of Degraded Semiconductor Inspection Images

**SEMICON India Hackathon 2026 — KLA Challenge submission.**

Lightweight (712,140 parameter) deep learning model for joint restoration and 2× super-resolution of grayscale semiconductor inspection images. Handles speckle noise, additive Gaussian noise, and 2× spatial downsampling in a single forward pass.

## Results

| Metric | Bicubic Baseline | GridGuardNet (ours) | Δ |
|---|---|---|---|
| PSNR (dB) | 22.85 | **27.34** | **+4.46 dB** |
| SSIM | 0.524 | **0.726** | **+0.202** |
| LPIPS | 0.466 | **0.362** | **−0.104** |

Evaluated on 320 held-out validation images (10% split, seed 42). Inference latency: **11 ms/image on H200**, expected ~15-20 ms on H100.

## Directory Structure

```
team_name/
├── run.py               # KLA evaluator entrypoint
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── models/
    ├── gridguard.py     # GridGuardNet architecture
    └── model_best.pt    # Trained checkpoint (~2.8 MB)
```

## Setup

Requires Python 3.10+ and NVIDIA GPU with CUDA 12.1+ (falls back to CPU if not available).

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
# or: venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

**No internet access required at runtime.** All model weights are included in `models/model_best.pt`. No API keys, no external downloads, no manual configuration.

## Running Inference

```bash
python run.py <input-dir> <output-dir>
```

**Example:**
```bash
python run.py ./test_input ./test_output
```

The script:
- Reads all `.npy` files from `<input-dir>`
- Creates `<output-dir>` if it does not exist
- Restores each image using the GridGuardNet model
- Writes one restored `.npy` file per input, using the same filename
- Prints progress every 100 files and final throughput

## Output Contract

Every output file guarantees:
- Grayscale array of shape **(H, W)** — 2× the input spatial dimensions
- dtype **float32**
- Values in **[0, 1]**
- No **NaN** or **Inf** values (post-inference sanitization)

Contract violations raise `AssertionError` before writing, so bad data is never silently produced.

Supported input shapes: `(H, W)`, `(H, W, 1)`, `(1, H, W)`, or `(1, 1, H, W)`. All are normalized to `(1, 1, H, W)` before the forward pass, then squeezed to `(H, W)` on output.

## Architecture

**Multi-branch parallel feature extractor with bicubic global residual skip.**

```
Noisy LR (128×128) ─┬─→ Bicubic 2× upsample ─────────────────────┐
                    │                                             │
                    └─→ Conv 3×3 → GroupNorm                       │
                            │                                      │
                            ├─→ NAFBlock × 6 (texture)             │
                            ├─→ MDTA × 2 (long-range structure)    │
                            └─→ EdgeBlock × 4 (edges)              │
                                    ↓                              │
                              Concat + Fusion 1×1                  │
                                    ↓                              │
                              NAFBlock × 3 (reconstruction)        │
                                    ↓                              │
                              PixelShuffle 2× (residual)           │
                                    ↓                              │
                                  Residual ──────────────────────  +
                                                                   ↓
                                                         Restored (256×256)
```

**Key design decisions:**

1. **Global bicubic skip.** Network only learns the residual correction. Far more parameter-efficient than learning the full mapping.
2. **NAFBlocks (Restormer family).** SimpleGate + depthwise conv is ~25% more expressive per parameter than plain Conv-ReLU-Conv.
3. **MDTA channel-attention.** O(C²) memory in the softmax means it stays safe at any spatial resolution (128, 256, 512+).
4. **Eval-only output clamping.** During training, clamping would zero gradients on every pixel where `base + residual` leaves `[0, 1]` — which happens constantly on speckle-noisy inputs. We clamp only at inference, preserving gradient signal during training.
5. **712,140 trainable parameters (96% of 740k budget).** Room to spare, no wasted capacity.

## Training Details

- **Data augmentation:** horizontal/vertical flips, 90° rotations, and **physics-informed synthetic degradation** (50% of batches synthesize fresh LR pairs from clean GT by applying random speckle σ ∈ [0.08, 0.30], Gaussian σ ∈ [0.02, 0.12], and 2× downsampling — matching KLA's stated forward degradation model).
- **Loss:** two-stage curriculum. Stage 1 (epochs 1-30): Charbonnier only. Stage 2 (epochs 31-150): composite = 0.25 · Charbonnier + 0.30 · MS-SSIM + 0.80 · LPIPS + 0.60 · log-Sobel edge + 0.15 · FFT magnitude L1. Linear warmup over 8 epochs at the Stage 1→2 transition.
- **Optimizer:** AdamW, LR 2e-4, cosine annealing to 1e-6, weight decay 1e-4, grad clip 0.5.
- **Precision:** bf16 autocast, TF32 matmul on H200. `torch.compile(mode='reduce-overhead')`.
- **Training time:** ~2.5 hours on NVIDIA H200.

## Hardware & Runtime

- **Inference latency:** 11.1 ms/image on H200 (measured over 3200 images). Expected 15-20 ms on H100.
- **Peak GPU memory:** <1 GB at batch size 1 for 128×128 input.
- **Model size on disk:** ~2.8 MB.
- **CPU fallback supported** (much slower, but functional).

## Dependencies

See `requirements.txt`. Only PyTorch and NumPy are needed at inference time. All other packages used during development (LPIPS for training loss, piq for MS-SSIM, matplotlib for visualization) are not required to run `run.py`.

## Team

[Team name and members here]

## References

1. Chen et al. (2022). *Simple Baselines for Image Restoration* (NAFNet). ECCV 2022.
2. Zamir et al. (2022). *Restormer: Efficient Transformer for High-Resolution Image Restoration*. CVPR 2022.
3. Zhai et al. (2023). *A Comprehensive Review of Deep Learning-Based Real-World Image Restoration*. IEEE Access, vol. 11, 21049-21067.
4. Monga et al. (2021). *Algorithm Unrolling: Interpretable, Efficient Deep Learning for Signal and Image Processing*. IEEE Signal Processing Magazine, 38(2), 18-44.