#!/usr/bin/env bash
# Finish the `dpo` env after build_env.sh died at step 6/7.
#
# Failure was: fairseq 0.12.2's PyPI sdist omits fairseq/clib/libbase/
# balanced_assignment.cpp, so the wheel build fails at the g++ stage. Rather
# than chase a fairseq build, we drop fairseq: ESM-IF1 does not import it.
# esm/inverse_folding/transformer_decoder.py says its contents were "adapted
# from the open source fairseq repository" -- the code is vendored, and the
# only imports are torch, scipy, biotite and esm's own modules. The smoke test
# at the end is what actually settles it.
set -euo pipefail

PREFIX=/mclellan_storage/cmm8727/envs/dpo
PIP="$PREFIX/bin/pip"
PY="$PREFIX/bin/python"
# Pin esm to the commit recorded in env/requirements.lock so the installed
# source matches the code this project was written against.
ESM_COMMIT=2b369911bb5b4b0dda914521b9475cad1656b2ac

step() { echo; echo "################ $* ################"; date -Is; }

step "scientific stack (no fairseq)"
"$PIP" install --no-cache-dir \
  "biotite==0.39.0" "biopython==1.83" "pandas==2.1.4" \
  "matplotlib==3.8.2" "seaborn==0.13.1" "tqdm" "pyyaml" "pytest"

step "esm @ ${ESM_COMMIT:0:7}"
"$PIP" install --no-cache-dir --no-deps \
  "git+https://github.com/facebookresearch/esm.git@${ESM_COMMIT}"

step "smoke test"
"$PY" - <<'PY'
import torch, numpy, biotite, esm, esm.inverse_folding
from esm.inverse_folding.util import score_sequence, get_sequence_loss, load_structure
from esm.inverse_folding.multichain_util import score_sequence_in_complex, _concatenate_coords
print("torch   ", torch.__version__)
print("numpy   ", numpy.__version__)
print("biotite ", biotite.__version__)
print("cuda    ", torch.cuda.is_available(), torch.cuda.device_count(), "device(s)")
a = esm.data.Alphabet.from_architecture("invariant_gvp")
print("alphabet prepend_bos=%s append_eos=%s" % (a.prepend_bos, a.append_eos))
print("esm.inverse_folding imports OK -- fairseq not required")
PY

step "load both checkpoints"
"$PY" - <<'PY'
import torch, esm
W = "/home/cmm8727/metastable/weights"
model, alphabet = esm.pretrained.load_model_and_alphabet_local(f"{W}/esm_if1_gvp4_t16_142M_UR50.pt")
n = sum(p.numel() for p in model.parameters())
print(f"vanilla ESM-IF1 loaded: {n/1e6:.1f}M params")
sd = torch.load(f"{W}/paired_weights.pt", map_location="cpu")
print("paired_weights.pt container:", type(sd).__name__, "entries:", len(sd))
missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing keys   :", len(missing))
print("unexpected keys:", len(unexpected))
for k in list(missing)[:5]:    print("   missing   ", k)
for k in list(unexpected)[:5]: print("   unexpected", k)
model.load_state_dict(sd, strict=True)
print("strict=True load OK -- checkpoints are drop-in compatible")
PY

echo; echo "ENV REPAIR COMPLETE"; date -Is
