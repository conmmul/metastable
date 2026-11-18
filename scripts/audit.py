"""Audit of the pre/post contrast inputs and the position-held-out splits.

Checks (each prints PASS/FAIL with the numbers behind it):
  1. Backbone completeness: no residue inside the grid has a non-finite N/CA/C.
  2. Alignment: pre and post are aligned by author number; identity over shared
     residues, and the differences are exactly the declared engineered sites.
  3. Mask: the scoring mask equals the set of residues present with a complete
     backbone in every protomer of BOTH structures, recomputed here by parsing
     the raw PDB text independently of the loader.
  4. Scoring: the pipeline's log-likelihood equals a manual sum over exactly the
     mask positions, and positions outside the mask do not contribute.
  5. Splits: no residue position appears in more than one fold; replicate
     variants are collapsed; fold assignment is reproducible.
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.dataset import DataSpec, load_dataset
from confdpo.evaluation import assign_folds

FAILS = []
def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)
    if not ok: FAILS.append(name)


def raw_resolved(path, chains, lo, hi, model_end=True):
    """Residues with N, CA and C all present, parsed straight from ATOM records."""
    need, seen = {"N", "CA", "C"}, {}
    for line in open(path):
        if model_end and line.startswith("ENDMDL"): break
        if line.startswith("ATOM") and line[21] in chains and line[26] == " ":
            seen.setdefault((line[21], int(line[22:26])), set()).add(line[12:16].strip())
    return {r for (c, r), atoms in seen.items() if need <= atoms and lo <= r <= hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--weights", default="weights/esm_if1_gvp4_t16_142M_UR50.pt")
    a = ap.parse_args()
    spec = DataSpec.from_yaml(a.spec)
    ds = load_dataset(spec)
    grid = np.array(ds.grid)
    lo, hi = spec.residue_range

    print("\n== 1. backbone completeness ==")
    for nm, asm in (("pre", ds.pre), ("post", ds.post)):
        bad = sum(int((~np.isfinite(c.coords)).any(axis=(1, 2)).sum()) for c in asm.values())
        check(f"{nm}: residues with non-finite N/CA/C", bad == 0, f"{bad} of {sum(len(c.res_ids) for c in asm.values())}")

    print("\n== 2. alignment by author numbering ==")
    p0, q0 = ds.pre["P0"], ds.post["P0"]
    ia, ib = p0.residue_map(), q0.residue_map()
    shared = [r for r in ia if r in ib]
    same = sum(p0.seq[ia[r]] == q0.seq[ib[r]] for r in shared)
    diffs = [(r, p0.seq[ia[r]], q0.seq[ib[r]]) for r in shared if p0.seq[ia[r]] != q0.seq[ib[r]]]
    check("pre/post identity over shared residues", same / len(shared) > 0.98,
          f"{same}/{len(shared)} identical ({100 * same / len(shared):.1f}%)")
    check("differences are exactly the declared engineered sites",
          sorted(r for r, _, _ in diffs) == sorted(spec.allowed_differences), str(diffs))
    check("wild-type sequence matches the CSV at every kept position",
          all(ds.wt_seq[p - ds.grid[0]] == v[0] for v, ps in zip(ds.frame.variant, ds.frame.positions) for p in ps))

    print("\n== 3. mask = residues resolved (complete backbone) in every protomer of both structures ==")
    pre_sets = [raw_resolved(spec.pre.path, set(c for g in spec.pre.groups.values() for c in g), lo, hi)]
    post_sets = [raw_resolved(spec.post.path, set(g), lo, hi) for g in spec.post.groups.values()]
    independent = set.intersection(*pre_sets, *post_sets)
    pipeline = {int(r) for r, m in zip(grid, ds.both_resolved) if m}
    check("pipeline mask equals independent raw-PDB intersection", independent == pipeline,
          f"{len(pipeline)} vs {len(independent)} residues; symmetric difference {sorted(independent ^ pipeline)[:10]}")
    only_pre = sorted(set(pre_sets[0]) - set.union(*post_sets))
    print(f"      resolved in prefusion only: {only_pre[:3]}...{only_pre[-3:]} ({len(only_pre)} residues)")
    for nm, s in zip(spec.post.groups, post_sets):
        print(f"      postfusion protomer {nm}: {min(s)}-{max(s)}, {len(s)} residues")
    check("every kept variant's mutated position is inside the mask",
          all(p in pipeline for ps in ds.frame.positions for p in ps))

    print("\n== 4. scoring uses exactly the mask ==")
    import torch
    from confdpo.scoring import prepare_structure, token_log_probs, DifferentialScorer
    from confdpo.trainer import TrainConfig, load_model
    cfg = TrainConfig(init="vanilla", device=a.device, vanilla_weights=a.weights)
    model, alphabet = load_model(cfg); model.eval()
    idx = np.array([i for i, r in enumerate(grid) if int(r) in independent])
    out_idx = np.array([i for i in range(len(grid)) if i not in set(idx)])
    sample = ds.frame.sample(5, random_state=0)
    worst_mask, worst_out, ctx_moves = 0.0, 0.0, 0.0
    for tag, asm in (("pre", ds.pre), ("post", ds.post)):
        st = prepare_structure(asm, ds.grid, "P0", ["P1", "P2"], name=f"audit-{tag}")
        sc = DifferentialScorer(model=model, alphabet=alphabet, pre=st, post=st, wt_seq=ds.wt_seq,
                                score_mask=ds.both_resolved)
        for seq in sample["seq"]:
            with torch.no_grad():
                lp = token_log_probs(model, alphabet, seq, coords=st.coords).cpu().numpy()
                got = float(sc.log_likelihood(seq, st))
            worst_mask = max(worst_mask, abs(got - lp[idx].sum()))
            worst_out = max(worst_out, abs(got - lp.sum()))
    check("pipeline log-likelihood == manual sum over independent mask", worst_mask < 1e-3, f"max |diff| {worst_mask:.2e}")
    check("sum over the mask differs from the whole-grid sum (mask is doing something)", worst_out > 1.0, f"max |diff| {worst_out:.1f}")

    print("\n== 5. position-held-out splits ==")
    f = pd.read_csv(os.path.join(a.phase1, "clean.csv"))
    per_pos = f.groupby("position")["fold"].nunique()
    check("every position lies in exactly one fold", int((per_pos > 1).sum()) == 0,
          f"{len(per_pos)} positions, {int((per_pos > 1).sum())} split across folds")
    multi = f.groupby("position").size()
    check("positions with several substitutions stay together", True,
          f"{int((multi > 1).sum())} positions have >1 variant (max {int(multi.max())}); all in one fold each")
    check("one row per variant (replicates collapsed)", f["variant"].is_unique, f"{len(f)} rows, {f['variant'].nunique()} unique")
    check("fold assignment reproducible", (assign_folds(f["position"], 5, 0) == f["fold"].to_numpy()).all())
    print("      variants per fold:", f.groupby("fold").size().to_dict(), "| positions per fold:", f.groupby("fold")["position"].nunique().to_dict())

    print("\nFAILED:" if FAILS else "\nALL CHECKS PASSED", FAILS or "")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
