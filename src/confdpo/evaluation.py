"""Position-held-out evaluation metrics and simple baselines.

Folds group variants by residue position, so a model is never scored on a
position whose other substitutions it saw. Zero-shot scores involve no
training, but are evaluated through the same folds so the numbers are directly
comparable with trained models later.

Confidence intervals resample whole positions (variants at one position are not
independent). `positive` is the binary pre-favouring call for AUROC; it is an
input, not derived here, because the threshold is a statement about the assay.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["assign_folds", "assert_position_disjoint", "evaluate_score", "fold_metrics",
           "mutant_residue_baseline", "blosum62_baseline", "oof_ridge", "paired_bootstrap_diff",
           "partial_spearman", "partial_spearman_ci", "null_stats", "swap_null", "post_shuffle_null"]


def assign_folds(groups: Sequence, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold index per row; every group lands wholly in one fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) < k:
        raise ValueError(f"{len(uniq)} groups cannot fill {k} folds")
    perm = np.random.default_rng(seed).permutation(uniq)
    fold_of = {g: i % k for i, g in enumerate(perm)}
    return np.array([fold_of[g] for g in groups])


def _position_set(frame: pd.DataFrame):
    """Residue positions touched by a frame, or None if it has no position column.
    Accepts a scalar `position` column or a `positions` column of tuples."""
    if "positions" in frame.columns:
        return {int(p) for ps in frame["positions"] for p in ps}
    if "position" in frame.columns:
        return {int(p) for p in frame["position"]}
    return None


def assert_position_disjoint(train: pd.DataFrame, val: pd.DataFrame) -> bool:
    """Raise if any residue position occurs in both frames.

    Sequence-level overlap is not enough: two different substitutions at one
    position are different sequences but not independent test cases. For
    multi-mutants, a variant touching any shared position counts. Returns False
    (with a warning) if the frames carry no position information, so a missing
    column is never mistaken for a clean split.
    """
    a, b = _position_set(train), _position_set(val)
    if a is None or b is None:
        import warnings
        warnings.warn("position overlap NOT checked: frames have no 'position'/'positions' column")
        return False
    shared = sorted(a & b)
    if shared:
        raise ValueError(f"{len(shared)} residue positions appear in both train and validation "
                         f"(first: {shared[:5]})")
    return True


def _spearman(x, y):
    from scipy.stats import spearmanr

    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _auroc(score, positive):
    from sklearn.metrics import roc_auc_score

    positive = np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return float("nan")
    return float(roc_auc_score(positive, score))


def _enrichment(score, positive, frac):
    positive = np.asarray(positive, bool)
    k = max(1, int(round(frac * len(score))))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    base = positive.mean()
    prec = positive[top].mean()
    return float(prec), float(prec / base) if base > 0 else float("nan"), k


def evaluate_score(
    score, label, positive, groups, top_frac: float = 0.1, n_boot: int = 1000, seed: int = 0
) -> Dict[str, float]:
    """Spearman, Pearson, AUROC and top-fraction enrichment, with CIs from
    resampling groups. Higher score must mean more pre-favouring."""
    score, label = np.asarray(score, float), np.asarray(label, float)
    positive, groups = np.asarray(positive, bool), np.asarray(groups)
    ok = np.isfinite(score)
    score, label, positive, groups = score[ok], label[ok], positive[ok], groups[ok]

    out = {"n": int(len(score)), "n_groups": int(len(np.unique(groups))),
           "spearman": _spearman(score, label),
           "pearson": float(np.corrcoef(score, label)[0, 1]) if np.ptp(score) > 0 else float("nan"),
           "auroc": _auroc(score, positive)}
    out["precision_at_k"], out["enrichment"], out["k"] = _enrichment(score, positive, top_frac)

    ids = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    sp, au = [], []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ids, len(ids), replace=True)])
        sp.append(_spearman(score[idx], label[idx]))
        au.append(_auroc(score[idx], positive[idx]))
    for name, d in (("spearman", sp), ("auroc", au)):
        d = np.array([v for v in d if np.isfinite(v)])
        lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) > 0.5 * n_boot else (np.nan, np.nan))
        out[f"{name}_lo"], out[f"{name}_hi"] = float(lo), float(hi)
    return out


def fold_metrics(score, label, positive, folds) -> pd.DataFrame:
    """Spearman and AUROC within each fold (a spread, not a CI)."""
    score, label, positive, folds = map(np.asarray, (score, label, positive, folds))
    rows = []
    for f in np.unique(folds):
        m = folds == f
        rows.append({"fold": int(f), "n": int(m.sum()),
                     "spearman": _spearman(score[m], label[m]),
                     "auroc": _auroc(score[m], positive[m])})
    return pd.DataFrame(rows)


def mutant_residue_baseline(mut_aa: Sequence[str], label, folds) -> np.ndarray:
    """Out-of-fold prediction: mean label of the same mutant residue in the
    other folds. A floor any structure-aware model should clear."""
    mut_aa, label, folds = np.asarray(mut_aa), np.asarray(label, float), np.asarray(folds)
    pred = np.full(len(label), np.nan)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        means = pd.Series(label[tr]).groupby(mut_aa[tr]).mean()
        pred[te] = pd.Series(mut_aa[te]).map(means).to_numpy(dtype=float)
    return pred


def blosum62_baseline(wt_aa: Sequence[str], mut_aa: Sequence[str]) -> np.ndarray:
    """BLOSUM62 substitution score. Not sign-adjusted: whether conservative
    substitutions are pre- or post-favouring is not known in advance."""
    from Bio.Align import substitution_matrices

    m = substitution_matrices.load("BLOSUM62")
    return np.array([m[w][a] for w, a in zip(wt_aa, mut_aa)], dtype=float)


def oof_ridge(X, y, folds, alpha: float = 1.0) -> np.ndarray:
    """Out-of-fold ridge predictions on standardized features; each fold is
    predicted by a model fit on the other folds only."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    X, y, folds = np.asarray(X, float), np.asarray(y, float), np.asarray(folds)
    pred = np.full(len(y), np.nan)
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        sc = StandardScaler().fit(X[tr])
        pred[te] = Ridge(alpha=alpha).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return pred


def paired_bootstrap_diff(score_a, score_b, label, positive, groups,
                          stat: str = "spearman", n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """stat(a) - stat(b) with a CI from resampling whole groups.

    Both scores are evaluated on the same resampled positions each time, so the
    interval is for the difference itself. This, not overlap of two separate
    intervals, is the criterion for calling one score better than another:
    the improvement is supported only if the interval excludes 0.
    """
    f = _spearman if stat == "spearman" else _auroc
    a, b = np.asarray(score_a, float), np.asarray(score_b, float)
    label, positive, groups = np.asarray(label, float), np.asarray(positive, bool), np.asarray(groups)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, label, positive, groups = a[ok], b[ok], label[ok], positive[ok], groups[ok]
    target = label if stat == "spearman" else positive
    ids = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ids, len(ids), replace=True)])
        d = f(a[idx], target[idx]) - f(b[idx], target[idx])
        if np.isfinite(d):
            diffs.append(d)
    pa, pb = f(a, target), f(b, target)
    lo, hi = np.percentile(diffs, [2.5, 97.5]) if len(diffs) > 0.5 * n_boot else (np.nan, np.nan)
    return {"stat": stat, "a": pa, "b": pb, "diff": pa - pb, "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0), "n": int(ok.sum())}


def partial_spearman(x, y, z) -> float:
    """Spearman correlation of x and y after removing the (rank) linear effect of
    z (one column or several). A drop toward 0 means z, not x, was carrying the
    association with y."""
    from scipy.stats import rankdata

    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.asarray(z, float)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in (z.T if z.ndim == 2 else [z])])

    def resid(v):
        return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

    return float(np.corrcoef(resid(rankdata(x)), resid(rankdata(y)))[0, 1])


def partial_spearman_ci(x, y, z, groups, n_boot: int = 1000, seed: int = 0):
    """(partial rho, lo, hi), CI from resampling whole groups."""
    x, y, z, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float), np.asarray(groups)
    point = partial_spearman(x, y, z)
    ids = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ids, len(ids), replace=True)])
        v = partial_spearman(x[idx], y[idx], z[idx])
        if np.isfinite(v):
            d.append(v)
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) > 0.5 * n_boot else (np.nan, np.nan)
    return point, float(lo), float(hi)


def paired_partial_diff(score_a, score_b, y, z, groups, n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """partial_spearman(a, y | z) - partial_spearman(b, y | z), CI from resampling whole
    groups; both scores see the same resample each time. Supported only if the CI excludes 0."""
    a, b, y, z, groups = (np.asarray(v, float) for v in (score_a, score_b, y, z, groups))
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(y) & np.isfinite(z)
    a, b, y, z, groups = a[ok], b[ok], y[ok], z[ok], groups[ok]
    pa, pb = partial_spearman(a, y, z), partial_spearman(b, y, z)
    ids = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(ids, len(ids), replace=True)])
        v = partial_spearman(a[idx], y[idx], z[idx]) - partial_spearman(b[idx], y[idx], z[idx])
        if np.isfinite(v):
            d.append(v)
    lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) > 0.5 * n_boot else (np.nan, np.nan)
    return {"rho_a": pa, "rho_b": pb, "diff": pa - pb, "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(np.isfinite(lo) and (lo > 0 or hi < 0))}


def null_stats(S, y, positive):
    """Spearman and AUROC of every ROW of S (n_rows x n) against y / positive."""
    from scipy.stats import rankdata

    S, y, positive = np.asarray(S, float), np.asarray(y, float), np.asarray(positive, bool)
    n = S.shape[1]
    R = rankdata(S, axis=1)
    Rc = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
    yr = rankdata(y)
    yc = (yr - yr.mean()) / yr.std()
    rho = (Rc @ yc) / n
    npos = positive.sum()
    auc = (R[:, positive].sum(1) - npos * (npos + 1) / 2) / (npos * (n - npos))
    return rho, auc


def _null_summary(obs_rho, obs_auc, rho, auc, centred: bool = False):
    """Summarize an observed statistic against a permutation null.

    Two-sided p is measured about the null's own centre: 0 / 0.5 for a null that
    is symmetric by construction (centred=False, the swap null), and the null's
    mean for a null that is not (centred=True, the post-shuffle null, whose
    centre is the signal the prefusion score alone already provides).
    p_upper_* is one-sided: the chance the null reaches the observed value or
    more, i.e. the evidence that the observed score is genuinely higher.
    """
    c_rho, c_auc = (rho.mean(), auc.mean()) if centred else (0.0, 0.5)
    two = lambda o, d, c: (1 + int((np.abs(d - c) >= abs(o - c)).sum())) / (len(d) + 1)
    up = lambda o, d: (1 + int((d >= o).sum())) / (len(d) + 1)
    return {"obs_spearman": obs_rho, "null_spearman_mean": float(rho.mean()), "null_spearman_sd": float(rho.std()),
            "null_spearman_lo": float(np.percentile(rho, 2.5)), "null_spearman_hi": float(np.percentile(rho, 97.5)),
            "p_spearman": two(obs_rho, rho, c_rho), "p_upper_spearman": up(obs_rho, rho),
            "obs_auroc": obs_auc, "null_auroc_mean": float(auc.mean()), "null_auroc_sd": float(auc.std()),
            "null_auroc_lo": float(np.percentile(auc, 2.5)), "null_auroc_hi": float(np.percentile(auc, 97.5)),
            "p_auroc": two(obs_auc, auc, c_auc), "p_upper_auroc": up(obs_auc, auc), "n_perm": int(len(rho))}


def swap_null(pre, post, y, positive, n_perm: int = 10000, seed: int = 0):
    """Null from randomly swapping which backbone is called pre and which post,
    independently per variant (the contrast's sign flips for swapped variants)."""
    d = np.asarray(pre, float) - np.asarray(post, float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    rho, auc = null_stats(signs * d[None], y, positive)
    o_rho, o_auc = null_stats(d[None], y, positive)
    return _null_summary(float(o_rho[0]), float(o_auc[0]), rho, auc)


def post_shuffle_null(pre, post, y, positive, n_perm: int = 10000, seed: int = 0):
    """Null that keeps each variant's prefusion score but pairs it with a
    postfusion score from a random other variant. If the observed contrast sits
    inside this null, the post score's variant-specific information adds nothing."""
    pre, post = np.asarray(pre, float), np.asarray(post, float)
    rng = np.random.default_rng(seed)
    S = pre[None] - np.stack([rng.permutation(post) for _ in range(n_perm)])
    rho, auc = null_stats(S, y, positive)
    o_rho, o_auc = null_stats((pre - post)[None], y, positive)
    return _null_summary(float(o_rho[0]), float(o_auc[0]), rho, auc, centred=True)
