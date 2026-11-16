#!/usr/bin/env bash
# Modernized replacement for protein-dpo/environment.yml.
# Original pins every conda build string (now delisted) and mixes cudatoolkit 11.3
# with the CUDA 12.1 stack, so it cannot solve. We keep the paper's MAJOR versions
# (py3.9 / torch 2.1.2 / numpy 1.x) and install via pip to avoid the conda solver
# on NFS. Target: RTX A5000, sm_86, driver 580.x -> cu121 wheels.
set -euo pipefail

export PATH="$HOME/miniconda3/bin:$PATH"
ENV_NAME="${ENV_NAME:-dpo}"
PYVER=3.9
TORCH=2.1.2
CUTAG=cu121

log() { echo "[$(date +%H:%M:%S)] $*"; }
run() { conda run -n "$ENV_NAME" --no-capture-output "$@"; }

log "=== creating env ${ENV_NAME} (python ${PYVER}) ==="
conda create -y -n "$ENV_NAME" "python=${PYVER}" pip

log "=== torch ${TORCH}+${CUTAG} ==="
run pip install --no-input \
    "torch==${TORCH}" "torchvision==0.16.2" \
    --index-url "https://download.pytorch.org/whl/${CUTAG}"

log "=== scientific stack (numpy pinned <2 for torch 2.1 ABI) ==="
run pip install --no-input \
    "numpy==1.26.3" "scipy==1.11.4" "pandas==2.1.4" "scikit-learn==1.3.2" \
    "biotite==0.39.0" "matplotlib==3.8.2" "seaborn==0.13.1" "tqdm==4.66.1" \
    "pyyaml==6.0.1"

log "=== PyG companions (prebuilt wheels for torch ${TORCH}+${CUTAG}, sm_86) ==="
run pip install --no-input "torch_geometric==2.4.0"
run pip install --no-input torch_scatter torch_sparse \
    -f "https://data.pyg.org/whl/torch-${TORCH}+${CUTAG}.html"

log "=== esm (from GitHub, per upstream README) ==="
run pip install --no-input "git+https://github.com/facebookresearch/esm.git"

log "=== verification ==="
run python - <<'PY'
import importlib, sys
import torch
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| cuda", torch.version.cuda)
print("cuda avail  ", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name}  {p.total_memory/1024**3:.1f} GiB  sm_{p.major}{p.minor}")

# Does ESM-IF1 actually need fairseq? Upstream environment.yml pins it, but we
# install it only if the import graph demands it.
import esm, esm.inverse_folding
print("esm         ", getattr(esm, "__version__", "?"))
print("fairseq req ", "fairseq" in sys.modules)
for m in ("torch_scatter", "torch_sparse", "torch_geometric", "biotite"):
    try:
        mod = importlib.import_module(m)
        print(f"  {m:17s} {getattr(mod,'__version__','ok')}")
    except Exception as e:
        print(f"  {m:17s} FAIL {type(e).__name__}: {e}")
PY

log "=== lockfile ==="
mkdir -p "$(dirname "$0")"
run pip freeze > "$(dirname "$0")/requirements.lock"
log "wrote $(dirname "$0")/requirements.lock"
log "DONE"
