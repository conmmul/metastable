#!/usr/bin/env bash
# Build the `dpo` conda env on rosalind (Ubuntu 22.04, 2x RTX A5000, sm_86, no sudo).
# Modernized from protein-dpo/environment.yml, which pins dead linux-64 build strings
# and incoherently requests both cudatoolkit 11.3 and the CUDA 12.1 stack.
set -euo pipefail

export PATH="$HOME/miniconda3/bin:$PATH"
# NOT in ~/miniconda3/envs: the helios NFS home deletes files at ~0.37 s each,
# so any conda cleanup pass over an ~18k-file env costs ~2 hours. Measured
# delete of 500 files: home 183 s vs /mclellan_storage 0.30 s.
CONDA_PREFIX_DPO=/mclellan_storage/cmm8727/envs/dpo
PY=3.9
TORCH=2.1.2
CUDA=cu121

step() { echo; echo "################ $* ################"; date -Is; }

step "1/7 create env ($CONDA_PREFIX_DPO, python $PY)"
mkdir -p "$(dirname "$CONDA_PREFIX_DPO")"
# Run from a fast-delete filesystem so conda's cleanup rsync does not land on home.
cd "$(dirname "$CONDA_PREFIX_DPO")"
conda create -y --prefix "$CONDA_PREFIX_DPO" python="$PY" -c conda-forge
PIP="$CONDA_PREFIX_DPO/bin/pip"
PYBIN="$CONDA_PREFIX_DPO/bin/python"

step "2/7 build tooling + numpy<2"
# numpy must stay <2: fairseq 0.12.2 and biotite 0.39 both break on the numpy 2 ABI.
# Pin setuptools<60 so fairseq's legacy setup.py builds.
"$PIP" install --no-cache-dir "pip<24" "setuptools<60" "wheel" "cython<3" "numpy==1.26.4"

step "3/7 pytorch $TORCH + $CUDA"
"$PIP" install --no-cache-dir \
  torch=="$TORCH" torchvision==0.16.2 torchaudio=="$TORCH" \
  --index-url "https://download.pytorch.org/whl/$CUDA"

step "4/7 verify CUDA before continuing"
"$PYBIN" - <<'PY'
import torch, sys
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("available:", torch.cuda.is_available(), "devices:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {p.name} sm_{p.major}{p.minor} {p.total_memory/2**30:.1f} GiB")
assert torch.cuda.is_available(), "CUDA not available -- stopping before PyG wheels"
assert torch.cuda.get_device_capability(0) == (8, 6), "expected sm_86 (A5000)"
PY

step "5/7 PyG companions from prebuilt sm_86 wheels"
# Source builds would need nvcc, which this box lacks. These wheels are prebuilt.
"$PIP" install --no-cache-dir \
  torch_scatter torch_sparse torch_cluster \
  -f "https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html"
"$PIP" install --no-cache-dir torch_geometric==2.4.0

step "6/7 fairseq 0.12.2 (ESM-IF1 transformer dep) + scientific stack"
# --no-build-isolation so the build sees the pinned numpy/cython above instead of
# pulling numpy 2.x into an isolated build env.
"$PIP" install --no-cache-dir --no-build-isolation \
  "omegaconf==2.0.6" "hydra-core==1.0.7" "antlr4-python3-runtime==4.8" \
  "fairseq==0.12.2"
"$PIP" install --no-cache-dir \
  "biotite==0.39.0" "biopython==1.83" "pandas==2.1.4" "scipy==1.11.4" \
  "scikit-learn==1.3.2" "matplotlib==3.8.2" "seaborn==0.13.1" "tqdm" "pyyaml"

step "7/7 esm (inverse folding) from GitHub"
"$PIP" install --no-cache-dir "git+https://github.com/facebookresearch/esm.git"

step "DONE -- smoke test"
"$PYBIN" - <<'PY'
import torch, esm, esm.inverse_folding, fairseq, biotite, numpy
print("torch     ", torch.__version__)
print("numpy     ", numpy.__version__)
print("fairseq   ", fairseq.__version__)
print("biotite   ", biotite.__version__)
print("cuda ok   ", torch.cuda.is_available(), torch.cuda.device_count(), "device(s)")
from esm.inverse_folding.util import score_sequence, get_sequence_loss, load_structure
from esm.inverse_folding.multichain_util import score_sequence_in_complex, _concatenate_coords
print("esm.inverse_folding imports OK")
PY
echo; echo "ENV PREFIX: $CONDA_PREFIX_DPO"; echo "ENV BUILD COMPLETE"; date -Is
