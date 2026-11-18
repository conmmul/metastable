"""List the parameter names that differ between the two checkpoints.

Matters because score.py does load_state_dict(..., strict=True); if the key
sets genuinely differ, the repo's documented usage would fail.
"""
import torch

van = torch.load("esm_if1_gvp4_t16_142M_UR50.pt", map_location="cpu", weights_only=False)["model"]
dpo = torch.load("paired_weights.pt", map_location="cpu", weights_only=False)

kv, kd = set(van), set(dpo)
print(f"only in vanilla ({len(kv - kd)}):")
for k in sorted(kv - kd):
    print("   ", k)
print(f"\nonly in dpo ({len(kd - kv)}):")
for k in sorted(kd - kv):
    print("   ", k)
