#!/usr/bin/env bash
set -e

# ---------------------------------------------------------------------------
# GridGuardNet full pipeline: purge -> smoke test -> train -> infer -> compare
# ---------------------------------------------------------------------------

# Hardcode the absolute path to the virtual environment's python executable.
PYTHON_EXEC="./venv/bin/python"

if [ ! -f "$PYTHON_EXEC" ]; then
    echo "ERROR: Virtual environment Python not found at $PYTHON_EXEC"
    echo "Ensure your virtual environment is named 'venv' in the current directory."
    exit 1
fi

# ---- Paths ----
LR_DIR="sample_data/train/NoisyLR"
GT_DIR="sample_data/train/GT"
WEIGHTS_DIR="./weights"
OUTPUT_DIR="./test_output"
COMPARISONS_DIR="./comparisons"

# ---- Training config ----
# Briefing target: 500 epochs, 75-epoch Stage 1, 10-epoch warmup.
# The deepened 712k-param model needs the full schedule to converge properly.
EPOCHS=500
STAGE1_EPOCHS=75
WARMUP_EPOCHS=10
BATCH_SIZE=32

echo "=========================================================="
echo " 1. Purging Old Artifacts and Cache"
echo "=========================================================="
rm -rf "${WEIGHTS_DIR}"/* "${OUTPUT_DIR}"/* "${COMPARISONS_DIR}"/*
mkdir -p "${WEIGHTS_DIR}" "${OUTPUT_DIR}" "${COMPARISONS_DIR}"
echo "Directories cleared and initialized."

echo "=========================================================="
echo " 1.5 Smoke Test (param count + forward pass)"
echo "=========================================================="
$PYTHON_EXEC -c "
import torch
from src.models.gridguard import GridGuardNet
device = 'cuda' if torch.cuda.is_available() else 'cpu'
m = GridGuardNet().to(device)
n = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f'Device: {device}')
print(f'Trainable params: {n:,} / 740,000 ({100*n/740000:.1f}%)')
assert n < 740_000, 'BUDGET EXCEEDED'
x = torch.randn(2, 1, 128, 128).to(device)
m.eval()
y = m(x)
assert y.shape == (2, 1, 256, 256), f'Bad output shape {y.shape}'
print(f'Forward OK: {tuple(x.shape)} -> {tuple(y.shape)}')
print(f'Output range: [{y.min().item():.3f}, {y.max().item():.3f}] (should be [0, 1])')
"

echo "=========================================================="
echo " 2. Launching Model Training"
echo "     Epochs=${EPOCHS}  Stage1=${STAGE1_EPOCHS}  Warmup=${WARMUP_EPOCHS}  Batch=${BATCH_SIZE}"
echo "=========================================================="
$PYTHON_EXEC train.py \
    --lr_dir "${LR_DIR}" \
    --gt_dir "${GT_DIR}" \
    --out_dir "${WEIGHTS_DIR}" \
    --epochs "${EPOCHS}" \
    --stage1_epochs "${STAGE1_EPOCHS}" \
    --warmup_epochs "${WARMUP_EPOCHS}" \
    --batch_size "${BATCH_SIZE}"

BEST_WEIGHTS="${WEIGHTS_DIR}/model_best.pt"
if [ ! -f "${BEST_WEIGHTS}" ]; then
    echo "WARNING: model_best.pt not found, falling back to model_final.pt"
    BEST_WEIGHTS="${WEIGHTS_DIR}/model_final.pt"
fi

echo "=========================================================="
echo " 3. Running Inference (no TTA -- see true model quality first)"
echo "=========================================================="
$PYTHON_EXEC inference.py \
    --input_dir "${LR_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --weights "${BEST_WEIGHTS}" \
    --tta 1

echo "=========================================================="
echo " 4. Generating 3-Panel Visual Comparisons"
echo "=========================================================="
if [ -f "compare.py" ]; then
    $PYTHON_EXEC compare.py
else
    echo "compare.py not found -- skipping visual comparison step."
    echo "(Add compare.py to the repo root if you want auto-generated panels.)"
fi

echo "=========================================================="
echo " Pipeline Complete."
echo "   Weights:     ${WEIGHTS_DIR}/model_best.pt"
echo "   Predictions: ${OUTPUT_DIR}"
echo "   Comparisons: ${COMPARISONS_DIR}"
echo "=========================================================="