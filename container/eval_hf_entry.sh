#!/bin/bash
set -euo pipefail
# Entry point executed INSIDE the container for HF/transformers eval.
# Called by run-hf-eval.sh or similar — do not run directly.
#
# Activates the virtual environment and runs eval_hf.py
# with W&B logging enabled (offline mode).

export WANDB_PROJECT=skbench
export WANDB_MODE=offline
export GIT_PYTHON_REFRESH=quiet

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <model-name> [additional-args...]" >&2
    exit 1
fi

MODEL_NAME="$1"
OTHER_ARGS=("${@:2}")

nvcc --version || true

# Ensure Mistral-derived tokenizers (e.g. Step-3.7-Flash) use the corrected
# regex in every process.
uv run python scripts/patch_transformers_mistral_regex.py

# Add CUDA 13.x libraries from the pip nvidia/cu13 package to LD_LIBRARY_PATH.
# This is needed because the container may not have system-wide CUDA libs visible.
CU13_LIB=$(uv run python - <<'PY'
import sysconfig, pathlib
site_packages = sysconfig.get_paths()["purelib"]
cu13 = pathlib.Path(site_packages) / "nvidia" / "cu13" / "lib"
print(cu13 if cu13.is_dir() else "")
PY
)
if [[ -n "$CU13_LIB" ]]; then
    export LD_LIBRARY_PATH="${CU13_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    echo "Using CUDA lib path: $CU13_LIB"
else
    echo "Warning: CUDA lib path (nvidia/cu13/lib) not found in site-packages."
    echo "If GPU fails to initialize, check that torch was installed with cu13 support."
fi

# Verify CUDA is visible before running
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Version:', torch.version.cuda)" || {
    echo "Error: PyTorch cannot access CUDA. Check CUDA library setup."
    exit 1
}

uv run python eval_hf.py \
    --model-name "$MODEL_NAME" \
    --wandb \
    --save-details \
    "${OTHER_ARGS[@]}"
