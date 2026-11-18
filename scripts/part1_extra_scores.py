"""Extra model scores for the Part 1 baselines.

matched coverage: residues resolved in only one conformation are masked in BOTH
  structures (every protomer), so the pre and post passes condition on the same
  residue set. The primary contrast does not do this (it only restricts the sum).
structure-blind: ESM-IF1 with every coordinate masked, scored on the WT-normalized
  summed log-likelihood over the same residues. A crude stand-in for a sequence-only
  model (NOT a true protein language model) that shows how much the backbone matters.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo import diagnostics as D
from confdpo.dataset import DataSpec, load_dataset
from confdpo.structure import restrict_chain
from confdpo.trainer import TrainConfig, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--out", default="results/part1")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--weights-dir", default="weights")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    spec = DataSpec.from_yaml(a.spec)
    ds = load_dataset(spec)
    f = pd.read_csv(os.path.join(a.phase1, "clean.csv"))
    seqs = f["seq"].tolist()
    keep = {int(r) for r, m in zip(ds.grid, ds.both_resolved) if m}
    matched = lambda asm: {k: restrict_chain(c, keep) for k, c in asm.items()}
    blank = lambda asm: {k: restrict_chain(c, set()) for k, c in asm.items()}
    pre_m, post_m = matched(ds.pre), matched(ds.post)
    blind = blank(ds.pre)

    for init in ("vanilla", "proteindpo"):
        cfg = TrainConfig(init=init, device=a.device,
                          vanilla_weights=os.path.join(a.weights_dir, "esm_if1_gvp4_t16_142M_UR50.pt"),
                          dpo_weights=os.path.join(a.weights_dir, "paired_weights.pt"))
        model, alphabet = load_model(cfg); model.eval()
        t0 = time.time()
        m = D.score_with_context(model, alphabet, pre_m, post_m, ds.grid, ds.wt_seq, seqs, ds.protomers,
                                 ds.protomers, True, ds.both_resolved, spec.allowed_differences)
        b = D.score_with_context(model, alphabet, blind, blind, ds.grid, ds.wt_seq, seqs, ["P0"],
                                 ds.protomers, False, ds.both_resolved, spec.allowed_differences)
        out = pd.DataFrame({"variant": f["variant"], "matched_pre": m["pre"], "matched_post": m["post"],
                            "matched_diff": m["differential"], "blind_ll": b["pre"]})
        finite = np.isfinite(out.drop(columns="variant")).all().all()
        print(f"[{init}] {len(out)} variants in {time.time() - t0:.0f}s; all finite: {finite}", flush=True)
        if not finite:
            print("   non-finite columns:", [c for c in out.columns[1:] if not np.isfinite(out[c]).all()])
        out.to_csv(os.path.join(a.out, f"extra_{init}.csv"), index=False)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
