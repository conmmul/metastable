"""Measure forward and forward+backward GPU memory vs. scored chain length.

Decision this informs: whether Phase 2 can fine-tune the whole model on a
trimeric backbone on one 24 GB A5000, or whether we need gradient checkpointing,
a single-protomer encoder context, or parameter-efficient tuning.

A class I fusion trimer concatenates to roughly 3x the protomer length, so a
1200-residue protomer means ~3600 encoder positions.
"""
import argparse
import sys

import numpy as np
import torch


def helix_coords(n, y_offset=0.0):
    import math

    radius, rise, turn = 2.3, 1.5, math.radians(100.0)
    i = np.arange(n)
    theta = i * turn
    ca = np.stack(
        [radius * np.cos(theta), radius * np.sin(theta) + y_offset, i * rise], axis=-1
    )
    n_atom = ca + np.array([0.45, -0.75, -1.0])
    c_atom = ca + np.array([-0.45, 0.75, 1.0])
    return np.stack([n_atom, ca, c_atom], axis=1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/cmm8727/metastable/weights/esm_if1_gvp4_t16_142M_UR50.pt")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--lengths", type=int, nargs="+", default=[250, 500, 1000, 1500])
    ap.add_argument("--chains", type=int, default=3, help="protomers in the encoder context")
    args = ap.parse_args()

    sys.path.insert(0, "src")
    import esm
    from confdpo.scoring import token_log_probs

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(args.weights)
    model = model.to(args.device).eval()

    print(f"{'protomer':>9} {'encoder':>8} {'fwd GiB':>9} {'fwd+bwd GiB':>12}  note")
    for L in args.lengths:
        pieces = [helix_coords(L)]
        for k in range(1, args.chains):
            pieces.append(np.full((10, 3, 3), np.nan, dtype=np.float32))
            pieces.append(helix_coords(L, y_offset=14.0 * k))
        coords = np.concatenate(pieces, axis=0)
        seq = "".join("MKVLDTAGWYQFSNEIRHPC"[i % 20] for i in range(L))

        for mode in ("fwd", "fwd+bwd"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(args.device)
            try:
                if mode == "fwd":
                    with torch.no_grad():
                        token_log_probs(model, alphabet, seq, coords=coords, device=args.device)
                    fwd = torch.cuda.max_memory_allocated(args.device) / 2**30
                else:
                    for p in model.parameters():
                        p.requires_grad_(True)
                    lp = token_log_probs(model, alphabet, seq, coords=coords, device=args.device)
                    lp.sum().backward()
                    model.zero_grad(set_to_none=True)
                    bwd = torch.cuda.max_memory_allocated(args.device) / 2**30
            except torch.cuda.OutOfMemoryError:
                if mode == "fwd":
                    fwd = float("nan")
                else:
                    bwd = float("nan")
                torch.cuda.empty_cache()
        note = "OOM on backward" if bwd != bwd else ""
        print(f"{L:>9} {coords.shape[0]:>8} {fwd:>9.2f} {bwd:>12.2f}  {note}")


if __name__ == "__main__":
    main()
