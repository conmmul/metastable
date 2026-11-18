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
