"""Inspect the two checkpoints to confirm they are drop-in compatible.

Run with the base env's python; only needs torch.
"""
import sys
import torch

NAMES = ["esm_if1_gvp4_t16_142M_UR50.pt", "paired_weights.pt"]


def summarize(name):
    print("=" * 64)
    print(name)
    try:
        obj = torch.load(name, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"  LOAD FAILED: {type(exc).__name__}: {exc}")
        return None

    print(f"  container: {type(obj).__name__}")
    if not isinstance(obj, dict):
        return None

    print(f"  top-level keys: {list(obj.keys())[:10]}")

    # Locate the actual parameter tensors.
    if all(isinstance(v, torch.Tensor) for v in obj.values()):
        sd = obj
        where = "<root>"
    else:
        for key in ("model", "state_dict", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                sd, where = obj[key], key
                break
        else:
            return None

    tensors = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    total = sum(v.numel() for v in tensors.values())
    print(f"  params under {where!r}: {len(tensors)} tensors, {total/1e6:.1f}M elements")
    print("  first 5 param names:")
    for k in list(tensors)[:5]:
        print(f"    {k}  {tuple(tensors[k].shape)}")
    return tensors


def main():
    loaded = {n: summarize(n) for n in NAMES}
    a, b = loaded[NAMES[0]], loaded[NAMES[1]]
    print("=" * 64)
    if a is None or b is None:
        print("COMPARISON SKIPPED (one side failed to load)")
        return 1

    ka, kb = set(a), set(b)
    print(f"vanilla tensors: {len(ka)}   dpo tensors: {len(kb)}")
    print(f"  only in vanilla: {len(ka - kb)}")
    print(f"  only in dpo    : {len(kb - ka)}")
    shared = ka & kb
    mismatched = [k for k in shared if a[k].shape != b[k].shape]
    print(f"  shared: {len(shared)}   shape mismatches: {len(mismatched)}")
    for k in mismatched[:5]:
        print(f"    {k}: {tuple(a[k].shape)} vs {tuple(b[k].shape)}")

    # How much did DPO actually move the weights?
    if shared and not mismatched:
        diffs = []
        for k in shared:
            if a[k].dtype.is_floating_point:
                denom = a[k].float().norm().item() or 1.0
                diffs.append(((b[k].float() - a[k].float()).norm().item() / denom, k))
        diffs.sort(reverse=True)
        print(f"  relative L2 drift, top 5 of {len(diffs)}:")
        for d, k in diffs[:5]:
            print(f"    {d:9.5f}  {k}")
        nonzero = sum(1 for d, _ in diffs if d > 1e-9)
        print(f"  tensors that changed at all: {nonzero}/{len(diffs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
