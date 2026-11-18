"""Out-of-fold supervised models on frozen features, with hyper-parameters chosen only
from the training positions of each outer fold (grouped inner CV)."""
import numpy as np

__all__ = ["oof_predict"]

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def _spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).statistic
    return -np.inf if not np.isfinite(r) else float(r)


def _fit_predict(kind, X_tr, y_tr, X_te, alpha):
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_tr)
    A, B = sc.transform(X_tr), sc.transform(X_te)
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=alpha).fit(A, y_tr).predict(B)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                         min_samples_leaf=20, l2_regularization=alpha,
                                         random_state=0).fit(A, y_tr).predict(B)


def oof_predict(X, y, folds, groups, kind: str = "ridge", alphas=ALPHAS, inner: int = 5, return_alpha=False):
    """Position-held-out out-of-fold predictions. For every outer fold the strength is
    picked by grouped inner CV inside that fold's TRAINING rows only, so the held-out
    fold never influences any choice."""
    from sklearn.model_selection import GroupKFold
    X, y, folds, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(folds), np.asarray(groups)
    pred, chosen = np.full(len(y), np.nan), {}
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        Xtr, ytr, gtr = X[tr], y[tr], groups[tr]
        score = {}
        for a in alphas:
            cv = []
            for i_tr, i_va in GroupKFold(inner).split(Xtr, ytr, gtr):
                cv.append(_spearman(_fit_predict(kind, Xtr[i_tr], ytr[i_tr], Xtr[i_va], a), ytr[i_va]))
            score[a] = float(np.mean(cv))
        best = max(score, key=score.get)
        chosen[int(f)] = best
        pred[te] = _fit_predict(kind, Xtr, ytr, X[te], best)
    return (pred, chosen) if return_alpha else pred
