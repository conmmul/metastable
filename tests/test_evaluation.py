import numpy as np
import pandas as pd
import pytest

from confdpo.evaluation import (assert_position_disjoint, assign_folds, blosum62_baseline, evaluate_score, fold_metrics,
                                mutant_residue_baseline)


def data(n=200, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n // 4), 4)
    y = rng.normal(size=n)
    return y + rng.normal(scale=noise, size=n), y, y > 0.5, g


def test_folds_keep_groups_intact_and_are_deterministic():
    g = np.repeat(np.arange(50), 3)
    f = assign_folds(g, 5, seed=1)
    for grp in np.unique(g):
        assert len(set(f[g == grp])) == 1
    assert np.array_equal(f, assign_folds(g, 5, seed=1))
    assert not np.array_equal(f, assign_folds(g, 5, seed=2))
    assert len(np.unique(f)) == 5
    with pytest.raises(ValueError):
        assign_folds(np.arange(3), 5)


def test_perfect_score_scores_perfectly():
    _, y, pos, g = data()
    r = evaluate_score(y, y, pos, g, n_boot=50)
    assert r["spearman"] == pytest.approx(1.0) and r["auroc"] == pytest.approx(1.0)
    assert r["enrichment"] == pytest.approx(1 / pos.mean(), rel=0.15)


def test_random_score_is_near_chance_and_ci_covers_it():
    _, y, pos, g = data(400)
    s = np.random.default_rng(5).normal(size=400)
    r = evaluate_score(s, y, pos, g, n_boot=300)
    assert abs(r["spearman"]) < 0.2 and 0.4 < r["auroc"] < 0.6
    assert r["spearman_lo"] < 0 < r["spearman_hi"] and r["auroc_lo"] < 0.5 < r["auroc_hi"]


def test_sign_matters():
    s, y, pos, g = data()
    a, b = evaluate_score(s, y, pos, g, n_boot=20), evaluate_score(-s, y, pos, g, n_boot=20)
    assert a["spearman"] == pytest.approx(-b["spearman"]) and a["auroc"] == pytest.approx(1 - b["auroc"])


def test_nonfinite_scores_are_ignored_and_counted():
    s, y, pos, g = data(100)
    s[:10] = np.nan
    assert evaluate_score(s, y, pos, g, n_boot=20)["n"] == 90


def test_single_class_gives_nan_auroc():
    s, y, _, g = data(100)
    assert np.isnan(evaluate_score(s, y, np.zeros(100, bool), g, n_boot=20)["auroc"])


def test_fold_metrics_shape():
    s, y, pos, g = data()
    t = fold_metrics(s, y, pos, assign_folds(g, 5))
    assert len(t) == 5 and t["n"].sum() == 200


def test_mutant_residue_baseline_is_out_of_fold():
    aa = np.array(list("PPPPIIII"))
    y = np.array([1., 1, 1, 1, 0, 0, 0, 0])
    folds = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    p = mutant_residue_baseline(aa, y, folds)
    assert np.allclose(p[:4], 1.0) and np.allclose(p[4:], 0.0)
    # a residue present in only one fold has no out-of-fold estimate
    p2 = mutant_residue_baseline(np.array(list("PPPPLLII")), y, np.array([0, 1, 0, 1, 0, 0, 1, 1]))
    assert np.isnan(p2[4]) and np.isnan(p2[5])


def test_blosum62_known_values():
    pytest.importorskip("Bio")
    b = blosum62_baseline(list("AWL"), list("AWI"))
    assert b.tolist() == [4.0, 11.0, 2.0]


def test_position_guard_accepts_disjoint_and_rejects_overlap():
    tr = pd.DataFrame({"position": [1, 2, 3]})
    assert assert_position_disjoint(tr, pd.DataFrame({"position": [4, 5]})) is True
    with pytest.raises(ValueError, match="both train and validation"):
        assert_position_disjoint(tr, pd.DataFrame({"position": [3, 9]}))


def test_position_guard_catches_a_shared_position_inside_a_multimutant():
    tr = pd.DataFrame({"positions": [(1, 2), (5,)]})
    assert_position_disjoint(tr, pd.DataFrame({"positions": [(7, 8)]}))
    with pytest.raises(ValueError, match="both train and validation"):
        assert_position_disjoint(tr, pd.DataFrame({"positions": [(8, 5)]}))


def test_position_guard_warns_when_it_cannot_check():
    with pytest.warns(UserWarning, match="NOT checked"):
        assert assert_position_disjoint(pd.DataFrame({"seq": ["A"]}), pd.DataFrame({"seq": ["B"]})) is False


def test_paired_partial_diff_separates_a_stability_proxy_from_a_conformation_score():
    from confdpo.evaluation import paired_partial_diff
    rng = np.random.default_rng(0)
    n = 600
    z = rng.normal(size=n)                      # stability proxy
    c = rng.normal(size=n)                      # the conformation signal
    y = c + 0.8 * z + 0.3 * rng.normal(size=n)
    a = c + 0.3 * rng.normal(size=n)            # tracks only the conformation signal
    b = z + 0.3 * rng.normal(size=n)            # tracks only the proxy
    groups = np.repeat(np.arange(60), 10)
    r = paired_partial_diff(a, b, y, z, groups, n_boot=200, seed=0)
    assert r["rho_a"] > 0.5 > r["rho_b"] + 0.4 and r["excludes_zero"] and r["lo"] > 0
    same = paired_partial_diff(a, a + 1e-9, y, z, groups, n_boot=100, seed=0)
    assert abs(same["diff"]) < 1e-6 and not same["excludes_zero"]


def test_frozen_oof_predict_never_uses_the_held_out_positions():
    from confdpo.frozen import oof_predict
    rng = np.random.default_rng(1)
    n = 300
    groups = np.repeat(np.arange(30), 10)
    folds = (groups % 5)
    X = rng.normal(size=(n, 4))
    y = X[:, 0] + 0.2 * rng.normal(size=n)
    p, alpha = oof_predict(X, y, folds, groups, "ridge", return_alpha=True)
    assert np.isfinite(p).all() and set(alpha) == set(range(5))
    assert np.corrcoef(p, y)[0, 1] > 0.9
    # corrupting the labels of one fold must not change that fold's predictions
    y2 = y.copy(); y2[folds == 2] = rng.normal(size=int((folds == 2).sum()))
    p2 = oof_predict(X, y2, folds, groups, "ridge")
    assert np.allclose(p[folds == 2], p2[folds == 2])
    assert np.isfinite(oof_predict(X, y, folds, groups, "hgb")).all()
