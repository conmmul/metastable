"""Part 1 controls.

1. Swap null: per variant, randomly swap which backbone is called pre/post.
2. Post-shuffle null: keep each variant's pre score, pair it with another variant's
   post score. Answers directly whether the post score's variant-specific
   information helps (the swap null alone cannot: pre-only already carries signal).
3. Partial correlation with the motavizumab signal (stability / expression
   confound). Runs ONLY if --mota-csv is given; otherwise reports NOT RUN.
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.evaluation import paired_partial_diff, partial_spearman_ci, post_shuffle_null, swap_null
from confdpo.part1 import load_part1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--part1", default="results/part1")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--mota-csv", default=None, help="table with the motavizumab signal per variant")
    ap.add_argument("--mota-variant-col", default="mutation")
    ap.add_argument("--mota-col", default=None)
    a = ap.parse_args()

    f, S, _ = load_part1(a.phase1, a.part1)
    C = S.pop("_components")
    y, pos, g = f["label"].to_numpy(), f["positive"].to_numpy(bool), f["position"].to_numpy()
    base = S["base ESM-IF1: contrast (no ref. correction)"][1]
    assert np.allclose(C["base_pre"] - C["base_post"], base, atol=1e-4), "contrast != pre - post"

    cases = {
        "base ESM-IF1 contrast": (C["base_pre"], C["base_post"]),
        "ProteinDPO contrast": (C["dpo_pre"], C["dpo_post"]),
        "ref-corrected contrast (DPO - base)": (C["dpo_pre"] - C["base_pre"], C["dpo_post"] - C["base_post"]),
        "base ESM-IF1 contrast, matched coverage": (C["matched_base_pre"], C["matched_base_post"]),
        "ProteinDPO contrast, matched coverage": (C["matched_dpo_pre"], C["matched_dpo_post"]),
    }
    rows = []
    for name, (pre, post) in cases.items():
        for kind, fn in (("swap pre/post per variant", swap_null), ("shuffle post across variants", post_shuffle_null)):
            rows.append({"score": name, "null": kind, **fn(pre, post, y, pos, a.n_perm, 0)})
    ctrl = pd.DataFrame(rows)
    ctrl.to_csv(os.path.join(a.part1, "controls.csv"), index=False)
    pd.set_option("display.width", 220)
    print("=== permutation nulls (observed vs null; two-sided empirical p) ===")
    print(ctrl[["score", "null", "obs_spearman", "null_spearman_mean", "null_spearman_lo", "null_spearman_hi",
                "p_spearman", "p_upper_spearman", "obs_auroc", "null_auroc_mean", "p_auroc", "p_upper_auroc"]].round(4).to_string(index=False))

    out = os.path.join(a.part1, "partial_mota.csv")
    if a.mota_csv is None:
        if os.path.exists(out): os.remove(out)
        print("\n=== partial correlation controlling for motavizumab signal ===\nNOT RUN: no motavizumab signal "
              "table supplied (--mota-csv). Variants and scores are ready; nothing was estimated or assumed.")
        return
    m = pd.read_csv(a.mota_csv, encoding="utf-8-sig")
    if a.mota_col is None or a.mota_col not in m.columns:
        raise SystemExit(f"--mota-col must name a column of {a.mota_csv}; have {list(m.columns)}")
    m = m.groupby(a.mota_variant_col)[a.mota_col].mean().rename("mota").reset_index()
    d = f[["variant"]].merge(m, left_on="variant", right_on=a.mota_variant_col, how="left")
    have = d["mota"].notna().to_numpy()
    print(f"\nmotavizumab signal found for {int(have.sum())}/{len(f)} variants")
    if have.sum() < 50:
        raise SystemExit("too few variants matched the motavizumab table")
    from scipy.stats import spearmanr
    z, yy, gg = d["mota"].to_numpy()[have], y[have], g[have]
    print(f"Spearman(motavizumab signal, ratio label) = {spearmanr(z, yy).statistic:+.3f}")
    prow = []
    for name, (grp, x) in S.items():
        if name.startswith("ridge") or "blind" in name:
            continue
        x = x[have]
        raw = spearmanr(x, yy).statistic
        r, lo, hi = partial_spearman_ci(x, yy, z, gg, a.n_boot, 0)
        prow.append({"score": name, "spearman_raw": raw, "corr_with_mota": spearmanr(x, z).statistic,
                     "partial": r, "partial_lo": lo, "partial_hi": hi})
    pr = pd.DataFrame(prow); pr.to_csv(out, index=False)
    print("\n=== partial Spearman with the ratio label, controlling for motavizumab signal ===")
    print(pr.round(3).to_string(index=False))

    pairs = [("base ESM-IF1: contrast (no ref. correction)", "base ESM-IF1: pre-only"),
             ("ProteinDPO: contrast (no ref. correction)", "ProteinDPO: pre-only"),
             ("base ESM-IF1: contrast, matched coverage", "base ESM-IF1: pre-only, matched coverage"),
             ("ref-corrected contrast (DPO - base)", "ref-corrected pre-only (DPO - base)")]
    rows = []
    for na, nb in pairs:
        if na in S and nb in S:
            rows.append({"a": na, "b": nb, **paired_partial_diff(S[na][1][have], S[nb][1][have], yy, z, gg, a.n_boot, 0)})
    pd.DataFrame(rows).to_csv(os.path.join(a.part1, "partial_paired.csv"), index=False)
    print("\n=== paired difference in partial Spearman (a - b), CI excludes 0 = supported ===")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
