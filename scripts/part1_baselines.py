"""Part 1 baselines on the Phase 1 position-held-out folds.

Every row: Spearman and AUROC with 95% CIs from resampling whole positions.
Comparisons: paired position-bootstrap CI on the DIFFERENCE; "supported" means
the interval excludes 0. Single-feature baselines are oriented so their own
Spearman is positive (generous to the baseline, conservative for our claims).
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.evaluation import evaluate_score, paired_bootstrap_diff
from confdpo.part1 import load_part1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--part1", default="results/part1")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    f, S, raw_feat = load_part1(a.phase1, a.part1)
    S.pop("_components")
    y, pos, g = f["label"].to_numpy(), f["positive"].to_numpy(bool), f["position"].to_numpy()

    rows = []
    for name, (grp, x) in S.items():
        m = evaluate_score(x, y, pos, g, 0.1, a.n_boot, 0)
        rows.append({"group": grp, "score": name, **{k: m[k] for k in
                     ("n", "spearman", "spearman_lo", "spearman_hi", "auroc", "auroc_lo", "auroc_hi", "enrichment")}})
    rows.append({"group": "baseline", "score": "unconditioned PLM (ESM-2)", "n": 0,
                 "note": "NOT RUN: no PLM weights available locally"})
    tab = pd.DataFrame(rows); tab.to_csv(os.path.join(a.part1, "baselines.csv"), index=False)

    def X(n):  # oriented copy for single-feature baselines
        s = S[n][1]
        if S[n][0] == "baseline" and n in raw_feat:
            rho = evaluate_score(s, y, pos, g, 0.1, 0, 0)["spearman"]
            return -s if rho < 0 else s
        return s
    pairs = [
        ("base contrast vs base pre-only", "base ESM-IF1: contrast (no ref. correction)", "base ESM-IF1: pre-only"),
        ("DPO contrast vs DPO pre-only", "ProteinDPO: contrast (no ref. correction)", "ProteinDPO: pre-only"),
        ("ref-corrected contrast vs ref-corrected pre-only", "ref-corrected contrast (DPO - base)", "ref-corrected pre-only (DPO - base)"),
        ("DPO contrast vs base contrast", "ProteinDPO: contrast (no ref. correction)", "base ESM-IF1: contrast (no ref. correction)"),
        ("DPO pre-only vs base pre-only", "ProteinDPO: pre-only", "base ESM-IF1: pre-only"),
        ("base pre-only vs BLOSUM62 (oriented)", "base ESM-IF1: pre-only", "BLOSUM62"),
        ("base pre-only vs simple features ridge", "base ESM-IF1: pre-only", "simple features (ridge, out-of-fold)"),
        ("base pre-only vs mutant residue mean", "base ESM-IF1: pre-only", "mutant residue mean (out-of-fold)"),
        ("base contrast vs simple features ridge", "base ESM-IF1: contrast (no ref. correction)", "simple features (ridge, out-of-fold)"),
        ("base pre-only vs structure-blind (base)", "base ESM-IF1: pre-only", "structure-blind ESM-IF1 (coords masked), base"),
        ("matched-coverage contrast vs standard contrast (base)", "base ESM-IF1: contrast, matched coverage", "base ESM-IF1: contrast (no ref. correction)"),
        ("matched-coverage contrast vs standard contrast (DPO)", "ProteinDPO: contrast, matched coverage", "ProteinDPO: contrast (no ref. correction)"),
        ("simple + base pre vs simple (does structure score add?)", "ridge: simple + base pre-only", "simple features (ridge, out-of-fold)"),
        ("simple + base pre + post vs simple + base pre (does post add?)", "ridge: simple + base pre + post", "ridge: simple + base pre-only"),
        ("simple + DPO pre + post vs simple + DPO pre (does post add?)", "ridge: simple + DPO pre + post", "ridge: simple + DPO pre-only"),
    ]
    prow = []
    for label, an, bn in pairs:
        r = {"comparison": label}
        for stat in ("spearman", "auroc"):
            d = paired_bootstrap_diff(X(an), X(bn), y, pos, g, stat, a.n_boot, 0)
            r.update({f"{stat}_diff": d["diff"], f"{stat}_lo": d["lo"], f"{stat}_hi": d["hi"],
                      f"{stat}_supported": d["excludes_zero"]})
        prow.append(r)
    pt = pd.DataFrame(prow); pt.to_csv(os.path.join(a.part1, "paired.csv"), index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print("=== scores (95% CI resampling positions) ===")
    print(tab.drop(columns=[c for c in ("note",) if c in tab]).round(3).to_string(index=False))
    print("\n=== paired differences A - B (supported = CI excludes 0) ===")
    show = pt.copy()
    for s in ("spearman", "auroc"):
        show[s] = [f"{d:+.3f} [{l:+.3f},{h:+.3f}]{' *' if u else ''}" for d, l, h, u in
                   zip(pt[f"{s}_diff"], pt[f"{s}_lo"], pt[f"{s}_hi"], pt[f"{s}_supported"])]
    print(show[["comparison", "spearman", "auroc"]].to_string(index=False))


if __name__ == "__main__":
    main()
