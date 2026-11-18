"""Learned-weight regression on the zero-shot pre/post scores.

label ~ w_pre * pre + w_post * post (+ intercept), ridge on standardized
features, evaluated out-of-fold on the SAME position-held-out folds used in
Phase 1. The fixed-weight differential is the special case w_post = -w_pre; if
the learned w_post is near zero (or has the wrong sign), the postfusion score is
not contributing. Also reports the effect of training with vs without the
ratio > 1 variants (always evaluated on all held-out variants).
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.evaluation import evaluate_score
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def oof_predict(X, y, folds, train_ok, alpha):
    pred, coefs = np.full(len(y), np.nan), []
    for f in np.unique(folds):
        te, tr = folds == f, (folds != f) & train_ok
        sc = StandardScaler().fit(X[tr])
        m = Ridge(alpha=alpha).fit(sc.transform(X[tr]), y[tr])
        pred[te] = m.predict(sc.transform(X[te]))
        coefs.append(m.coef_)
    return pred, np.array(coefs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or a.phase1

    f = pd.read_csv(os.path.join(a.phase1, "clean.csv"))
    y, folds = f["label"].to_numpy(), f["fold"].to_numpy()
    onehot = pd.get_dummies(f["mut_aa"]).to_numpy(float)
    rows, coef_rows = [], []
    for init in ("vanilla", "proteindpo"):
        s = pd.read_csv(os.path.join(a.phase1, f"scores_{init}.csv"))
        assert (s["variant"] == f["variant"]).all(), "score/variant order mismatch"
        for ctx in ("ctx", "alone"):
            pre, post = s[f"pre_{ctx}"].to_numpy(), s[f"post_{ctx}"].to_numpy()
            sets = {"pre": np.c_[pre], "post": np.c_[post], "pre+post": np.c_[pre, post],
                    "pre+post+mutant residue": np.c_[pre, post, onehot]}
            for fname, X in sets.items():
                for train_name, train_ok in (("train: all", np.ones(len(f), bool)),
                                             ("train: excl. ratio>1", ~f["flag_ratio_gt1"].to_numpy())):
                    pred, co = oof_predict(X, y, folds, train_ok, a.alpha)
                    m = evaluate_score(pred, y, f["positive"], f["position"], 0.1, a.n_boot, 0)
                    rows.append({"init": init, "context": ctx, "features": fname, "training": train_name,
                                 **{k: m[k] for k in ("spearman", "spearman_lo", "spearman_hi", "auroc", "auroc_lo", "auroc_hi", "enrichment")}})
                    if fname == "pre+post" and train_name == "train: all":
                        coef_rows.append({"init": init, "context": ctx,
                                          "w_pre": co[:, 0].mean(), "w_pre_sd": co[:, 0].std(),
                                          "w_post": co[:, 1].mean(), "w_post_sd": co[:, 1].std()})
        rows.append({"init": init, "context": "ctx", "features": "fixed differential (pre - post)",
                     "training": "none", **{k: v for k, v in evaluate_score(
                         s["differential_ctx"], y, f["positive"], f["position"], 0.1, a.n_boot, 0).items()
                         if k in ("spearman", "spearman_lo", "spearman_hi", "auroc", "auroc_lo", "auroc_hi", "enrichment")}})
    res, co = pd.DataFrame(rows), pd.DataFrame(coef_rows)
    res.to_csv(os.path.join(out, "two_score_regression.csv"), index=False)
    co.to_csv(os.path.join(out, "two_score_coefficients.csv"), index=False)
    pd.set_option("display.width", 220)
    show = res[res["context"] == "ctx"]
    print("=== position-held-out, trimer-context scores (ridge alpha=%g) ===" % a.alpha)
    print(show.round(3).to_string(index=False))
    print("\n=== learned weights on standardized pre/post (mean +- sd over folds) ===")
    print(co.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
