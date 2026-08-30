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
LR_DIR="NoisyLR"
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