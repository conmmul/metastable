"""Supervised models on FROZEN features (no language-model training), position-held-out CV.

Primary comparison, fixed before running: feature set "C: everything" (ridge) vs the
reference "REF: simple + base pre + post" (the best learned baseline so far), paired
position-bootstrap CI on the Spearman and AUROC difference; supported only if the CI
excludes 0. Everything else is exploratory. Ridge strength comes from grouped inner CV on
each fold's training positions only. The motavizumab signal is never a feature.
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.dataset import DataSpec, load_dataset
from confdpo.evaluation import evaluate_score, paired_bootstrap_diff, paired_partial_diff, partial_spearman_ci
from confdpo.features import substitution_features
from confdpo.frozen import oof_predict
from confdpo.geometry import geometry_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--phase1", default="results/phase1_v2")
    ap.add_argument("--part1", default="results/part1_v2")
    ap.add_argument("--labels", default="inputs/Mut_ratio.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    f = pd.read_csv(os.path.join(a.phase1, "clean.csv"))
    y, folds, pos, g = f.label.to_numpy(), f.fold.to_numpy(), f.positive.to_numpy(bool), f.position.to_numpy()
    sv, sp = (pd.read_csv(os.path.join(a.phase1, f"scores_{k}.csv")) for k in ("vanilla", "proteindpo"))
    tv, tp = (pd.read_csv(os.path.join(a.part1, f"site_{k}.csv")) for k in ("vanilla", "proteindpo"))
    for d in (sv, sp, tv, tp):
        assert (d.variant == f.variant).all(), "variant order mismatch"

    ds = load_dataset(DataSpec.from_yaml(a.spec))
    geo = geometry_table(ds.pre, ds.post, ds.grid).set_index("position").loc[f.position].reset_index(drop=True)
    G = geo[["burial_pre", "burial_post", "d_burial", "iface_pre", "iface_post", "d_iface", "displacement"]]
    assert np.isfinite(G.to_numpy()).all(), "geometry has gaps at kept variants"
    simple = substitution_features(f.wt_aa, f.mut_aa)

    def site(t):
        d = pd.DataFrame({"s_pre": t.lp_pre_mut - t.lp_pre_wt, "s_post": t.lp_post_mut - t.lp_post_wt})
        d["s_contrast"] = d.s_pre - d.s_post
        d["lp_pre_wt"], d["lp_post_wt"], d["ent_pre"], d["ent_post"] = t.lp_pre_wt, t.lp_post_wt, t.ent_pre, t.ent_post
        return d
    seqs = lambda s: pd.DataFrame({"w_pre": s.pre_ctx, "w_post": s.post_ctx})

    sets = {
        "REF: simple + base pre + post": pd.concat([simple, seqs(sv)], axis=1),
        "A: simple + base site (pre/post marginals)": pd.concat([simple, site(tv)], axis=1),
        "B: A + geometry": pd.concat([simple, site(tv), G], axis=1),
        "C: everything (base + DPO whole-seq and site, geometry)":
            pd.concat([simple, site(tv), G, seqs(sv), seqs(sp), site(tp).add_prefix("dpo_")], axis=1),
        "G: simple + geometry only (no language model)": pd.concat([simple, G], axis=1),
    }
    REF, PRIMARY = "REF: simple + base pre + post", "C: everything (base + DPO whole-seq and site, geometry)"
    preds, alphas = {}, {}
    for n, X in sets.items():
        preds[n], alphas[n] = oof_predict(X, y, folds, g, "ridge", return_alpha=True)
    preds["C-HGB: C with gradient boosting (exploratory)"] = oof_predict(sets[PRIMARY], y, folds, g, "hgb", alphas=(1.0,))
    preds["zero-shot: base contrast"] = sv.differential_ctx.to_numpy()
    preds["zero-shot: base pre-only"] = sv.pre_ctx.to_numpy()

    rows = []
    for n, p in preds.items():
        m = evaluate_score(p, y, pos, g, 0.1, a.n_boot, 0)
        rows.append({"model": n, **{k: m[k] for k in ("spearman", "spearman_lo", "spearman_hi", "auroc", "auroc_lo", "auroc_hi")},
                     "n_features": sets[n].shape[1] if n in sets else np.nan,
                     "alphas": str(alphas.get(n, ""))})
    tab = pd.DataFrame(rows); tab.to_csv(os.path.join(a.part1, "frozen_models.csv"), index=False)

    prow = []
    for n in preds:
        if n == REF:
            continue
        r = {"model": n, "vs": REF}
        for st in ("spearman", "auroc"):
            d = paired_bootstrap_diff(preds[n], preds[REF], y, pos, g, st, a.n_boot, 0)
            r.update({f"{st}_diff": d["diff"], f"{st}_lo": d["lo"], f"{st}_hi": d["hi"], f"{st}_supported": d["excludes_zero"]})
        prow.append(r)
    pd.DataFrame(prow).to_csv(os.path.join(a.part1, "frozen_paired.csv"), index=False)

    m = pd.read_csv(a.labels, encoding="utf-8-sig").groupby("mutation").mean_MOTA.mean()
    z = f.variant.map(m).to_numpy()
    have = np.isfinite(z)
    qrow = []
    for n in preds:
        r, lo, hi = partial_spearman_ci(preds[n][have], y[have], z[have], g[have], 1000, 0)
        d = paired_partial_diff(preds[n][have], preds[REF][have], y[have], z[have], g[have], 1000, 0) if n != REF else {}
        qrow.append({"model": n, "partial": r, "partial_lo": lo, "partial_hi": hi,
                     "diff_vs_ref": d.get("diff", np.nan), "diff_lo": d.get("lo", np.nan), "diff_hi": d.get("hi", np.nan)})
    pd.DataFrame(qrow).to_csv(os.path.join(a.part1, "frozen_partial.csv"), index=False)

    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print(tab.round(3).to_string(index=False))
    print("\n=== paired vs REF (CI excludes 0 = supported) ===")
    print(pd.DataFrame(prow).round(3).drop(columns="vs").to_string(index=False))
    print("\n=== partial Spearman controlling for motavizumab signal ===")
    print(pd.DataFrame(qrow).round(3).to_string(index=False))
    # which geometry features carry signal on their own (exploratory)
    from scipy.stats import spearmanr
    print("\n=== single feature Spearman with label ===")
    for c in G.columns:
        print(f"  {c:14s} {spearmanr(G[c], y).statistic:+.3f}")


if __name__ == "__main__":
    main()
