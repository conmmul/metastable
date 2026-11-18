import numpy as np
import pandas as pd
import pytest

from confdpo.evaluation import oof_ridge, paired_bootstrap_diff
from confdpo.features import substitution_features
from confdpo.structure import ChainStructure, restrict_chain


def test_substitution_feature_values():
    pytest.importorskip("Bio")
    f = substitution_features(list("AWD"), list("VWK"))
    assert f["d_hydropathy"].tolist() == pytest.approx([2.4, 0.0, -3.9 - -3.5])
    assert f["d_volume"].tolist() == pytest.approx([51.4, 0.0, 168.6 - 111.1])
    assert f["d_charge"].tolist() == [0.0, 0.0, 2.0]
    assert f["blosum62"].tolist() == [0.0, 11.0, -1.0]


def data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n // 3), 3)
    y = rng.normal(size=n)
    return y, g, y > 0.3


def test_paired_diff_is_zero_for_identical_scores():
    y, g, pos = data()
    s = y + np.random.default_rng(1).normal(size=len(y))
    r = paired_bootstrap_diff(s, s, y, pos, g, n_boot=100)
    assert r["diff"] == 0 and r["lo"] == 0 and r["hi"] == 0 and not r["excludes_zero"]


def test_paired_diff_detects_a_clearly_better_score_and_flips_sign():
    y, g, pos = data(600)
    rng = np.random.default_rng(2)
    good, bad = y + rng.normal(scale=0.3, size=600), y + rng.normal(scale=3.0, size=600)
    r = paired_bootstrap_diff(good, bad, y, pos, g, n_boot=300)
    assert r["diff"] > 0.3 and r["excludes_zero"] and r["lo"] > 0
    r2 = paired_bootstrap_diff(bad, good, y, pos, g, n_boot=300, stat="auroc")
    assert r2["diff"] < 0 and r2["excludes_zero"]


def test_paired_diff_does_not_call_two_noise_scores_different():
    y, g, pos = data(600)
    rng = np.random.default_rng(3)
    r = paired_bootstrap_diff(rng.normal(size=600), rng.normal(size=600), y, pos, g, n_boot=300)
    assert not r["excludes_zero"]


def test_oof_ridge_never_trains_on_the_fold_it_predicts():
    rng = np.random.default_rng(4)
    X, folds = rng.normal(size=(60, 3)), np.repeat(np.arange(3), 20)
    y = X @ [1.0, 0.0, 0.0] + rng.normal(scale=.1, size=60)
    pred = oof_ridge(X, y, folds)
    # corrupt only fold 0's labels: its own predictions must not move
    y2 = y.copy(); y2[folds == 0] += 100
    pred2 = oof_ridge(X, y2, folds)
    assert np.allclose(pred[folds == 0], pred2[folds == 0])
    assert not np.allclose(pred[folds == 1], pred2[folds == 1])


def test_restrict_chain():
    c = ChainStructure("A", np.array([1, 2, 3]), "MKV", np.ones((3, 3, 3), np.float32))
    assert list(restrict_chain(c, {1, 3}).res_ids) == [1, 3] and restrict_chain(c, {1, 3}).seq == "MV"
    e = restrict_chain(c, set())
    assert len(e.res_ids) == 0 and e.seq == "" and e.coords.shape == (0, 3, 3)


# ------------------------------------------------------------------ controls
from scipy.stats import spearmanr  # noqa: E402
from confdpo.evaluation import (null_stats, partial_spearman, partial_spearman_ci,  # noqa: E402
                                post_shuffle_null, swap_null)


def test_null_stats_match_scipy_row_by_row():
    rng = np.random.default_rng(0)
    S, y = rng.normal(size=(4, 80)), rng.normal(size=80)
    pos = y > 0.4
    rho, auc = null_stats(S, y, pos)
    from sklearn.metrics import roc_auc_score
    for i in range(4):
        assert rho[i] == pytest.approx(spearmanr(S[i], y).statistic)
        assert auc[i] == pytest.approx(roc_auc_score(pos, S[i]))


def test_partial_spearman_removes_a_pure_confounder():
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    x, y = z + rng.normal(scale=.3, size=500), z + rng.normal(scale=.3, size=500)
    assert spearmanr(x, y).statistic > 0.8
    assert abs(partial_spearman(x, y, z)) < 0.15


def test_partial_spearman_keeps_a_real_association():
    rng = np.random.default_rng(2)
    z, u = rng.normal(size=500), rng.normal(size=500)
    x, y = u + 0.5 * z, u + 0.5 * z + rng.normal(scale=.3, size=500)
    assert partial_spearman(x, y, z) > 0.8
    assert partial_spearman(x, y, np.c_[z, rng.normal(size=500)]) > 0.8


def test_partial_spearman_ci_brackets_the_point():
    rng = np.random.default_rng(3)
    z = rng.normal(size=300); u = rng.normal(size=300)
    x, y = u + z, u + z + rng.normal(size=300)
    r, lo, hi = partial_spearman_ci(x, y, z, np.repeat(np.arange(100), 3), n_boot=200)
    assert lo < r < hi


def test_swap_null_is_centred_on_zero_and_rejects_a_real_signal():
    rng = np.random.default_rng(4)
    y = rng.normal(size=400)
    pre = y + rng.normal(scale=.5, size=400)
    post = rng.normal(size=400)
    r = swap_null(pre, post, y, y > 0.3, n_perm=2000)
    assert abs(r["null_spearman_mean"]) < 0.01 and r["obs_spearman"] > 0.3 and r["p_spearman"] < 0.01
    noise = swap_null(rng.normal(size=400), rng.normal(size=400), y, y > 0.3, n_perm=2000)
    assert noise["p_spearman"] > 0.01


def test_post_shuffle_null_shows_whether_post_carries_information():
    rng = np.random.default_rng(5)
    y = rng.normal(size=400)
    pre = y + rng.normal(size=400)
    informative = -y + rng.normal(scale=.5, size=400)  # post is anti-correlated with y
    useless = rng.normal(size=400)
    r_good = post_shuffle_null(pre, informative, y, y > 0.3, n_perm=2000)
    r_bad = post_shuffle_null(pre, useless, y, y > 0.3, n_perm=2000)
    assert r_good["p_spearman"] < 0.01
    assert r_bad["p_spearman"] > 0.05


def test_post_shuffle_p_is_measured_about_the_null_centre_and_detects_a_harmful_post():
    rng = np.random.default_rng(6)
    y = rng.normal(size=400)
    pre = y + rng.normal(size=400)
    harmful = y + rng.normal(scale=.5, size=400)  # subtracting a y-correlated score hurts
    r = post_shuffle_null(pre, harmful, y, y > 0.3, n_perm=2000)
    assert r["obs_spearman"] < r["null_spearman_lo"], "real post information lowers the correlation"
    assert r["p_spearman"] < 0.01 and r["p_upper_spearman"] > 0.99
    # the null is centred well away from 0, so a p measured about 0 would have been wrong
    assert r["null_spearman_mean"] > 0.2
