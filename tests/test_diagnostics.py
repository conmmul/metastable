import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biotite", reason="needs the dpo env")

from conftest import HELIX_SEQ, write_pdb  # noqa: E402
from confdpo import diagnostics as D  # noqa: E402


def bb(x, y, z=0.0):
    """A tiny non-degenerate N/CA/C triple centred (CA) at (x, y, z)."""
    return np.array([[x - 1.4, y, z], [x, y, z], [x + 1.4, y, z]])


@pytest.fixture
def two_chain(tmp_path):
    """Chain A: 5 residues 20 A apart along x. Chain B: two residues beside A1
    and A2. In 'post', B's second residue is moved far away."""
    a = [(i + 1, "A", bb(20.0 * i, 0.0)) for i in range(5)]
    pre_b = [(1, "G", bb(0.0, 6.0)), (2, "G", bb(20.0, 6.0))]
    post_b = [(1, "G", bb(0.0, 6.0)), (2, "G", bb(20.0, 90.0))]
    pre = write_pdb(tmp_path / "pre.pdb", {"A": a, "B": pre_b})
    post = write_pdb(tmp_path / "post.pdb", {"A": a, "B": post_b})
    return pre, post, [1, 2, 3, 4, 5]


def test_interface_flags_by_distance(two_chain):
    pre, _, grid = two_chain
    f = D.interface_flags(pre, grid, ["A"], ["A", "B"], cutoff=8.0)
    assert f.tolist() == [True, True, False, False, False]


def test_cutoff_changes_the_call(two_chain):
    pre, _, grid = two_chain
    assert D.interface_flags(pre, grid, ["A"], ["A", "B"], cutoff=5.0).sum() == 0
    assert D.interface_flags(pre, grid, ["A"], ["A", "B"], cutoff=25.0).sum() >= 3


def test_single_chain_has_no_interface(two_chain):
    pre, _, grid = two_chain
    assert not D.interface_flags(pre, grid, ["A"], ["A"], cutoff=100.0).any()


def test_position_classes_and_strata(two_chain):
    pre, post, grid = two_chain
    fp = D.interface_flags(pre, grid, ["A"], ["A", "B"], 8.0)
    fq = D.interface_flags(post, grid, ["A"], ["A", "B"], 8.0)
    pc = D.position_classes(fp, fq, grid)
    assert pc == {1: "shared", 2: "pre_only", 3: "none", 4: "none", 5: "none"}
    assert D.variant_stratum([2], pc) == "interface_differs"
    assert D.variant_stratum([1], pc) == "interface_shared"
    assert D.variant_stratum([3, 4], pc) == "non_interface"
    # first applicable stratum wins, in priority order
    assert D.variant_stratum([1, 2, 3], pc) == "interface_differs"
    assert D.variant_stratum([1, 3], pc) == "interface_shared"


def test_unresolved_residue_is_not_called_interface(tmp_path):
    a = [(1, "A", bb(0, 0)), (3, "A", bb(40, 0))]
    b = [(1, "G", bb(0, 5))]
    p = write_pdb(tmp_path / "x.pdb", {"A": a, "B": b})
    f = D.interface_flags(p, [1, 2, 3], ["A"], ["A", "B"], 8.0)
    assert f.tolist() == [True, False, False], "slot 2 is unresolved => False, not unknown-as-contact"


# ----------------------------------------------------------------- statistics
def test_bootstrap_matches_plain_spearman_and_brackets_it():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(30), 3)
    x = rng.normal(size=90)
    y = x + rng.normal(scale=0.5, size=90)
    from scipy.stats import spearmanr
    rho, lo, hi = D.cluster_bootstrap_spearman(x, y, g, n_boot=300)
    assert rho == pytest.approx(spearmanr(x, y).statistic)
    assert lo < rho < hi


def test_cluster_interval_is_wider_than_naive_when_positions_are_correlated():
    """Within a position, variants share a shift; resampling variants would
    overstate certainty. The cluster interval must be the wider one."""
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 8)
    shift = rng.normal(size=20)[g]
    x, y = shift + rng.normal(scale=.2, size=160), shift + rng.normal(scale=.2, size=160)
    _, clo, chi = D.cluster_bootstrap_spearman(x, y, g, n_boot=400)
    _, nlo, nhi = D.cluster_bootstrap_spearman(x, y, np.arange(160), n_boot=400)
    assert (chi - clo) > (nhi - nlo)


def test_few_groups_gives_nan_interval_and_constant_gives_nan_rho():
    r, lo, hi = D.cluster_bootstrap_spearman(np.arange(6.0), np.arange(6.0), np.array([0, 0, 1, 1, 2, 2]))
    assert r == pytest.approx(1.0) and np.isnan(lo) and np.isnan(hi)
    r, _, _ = D.cluster_bootstrap_spearman(np.ones(10), np.arange(10.0), np.arange(10))
    assert np.isnan(r)


def test_stratified_report_and_context_effect_shapes():
    rng = np.random.default_rng(2)
    n = 90
    df = pd.DataFrame({
        "stratum": np.repeat(D.STRATA, 30), "group": np.tile(np.arange(30), 3),
        "label": rng.normal(size=n), "differential_ctx": rng.normal(size=n),
        "differential_alone": rng.normal(size=n),
    })
    df["delta_differential"] = np.where(df["stratum"] == "non_interface", 0.1, 1.0) * rng.normal(size=n)
    rep = D.stratified_report(df, ["differential_ctx", "differential_alone"], n_boot=50)
    assert set(rep["stratum"]) == {"all", *D.STRATA} and len(rep) == 8
    assert (rep[rep.stratum == "all"]["n"] == n).all()
    eff = D.context_effect_by_stratum(df)
    assert list(eff["stratum"]) == list(D.STRATA)
    assert eff.set_index("stratum").loc["interface_differs", "x_vs_non_interface"] > 3


# ---------------------------------------------------------------- model-level
WEIGHTS = os.environ.get(
    "CONFDPO_ESMIF_WEIGHTS", "/home/cmm8727/metastable/weights/esm_if1_gvp4_t16_142M_UR50.pt")


@pytest.fixture(scope="module")
def model_alphabet():
    esm = pytest.importorskip("esm")
    if not os.path.exists(WEIGHTS):
        pytest.skip("weights not found")
    m, a = esm.pretrained.load_model_and_alphabet_local(WEIGHTS)
    return m.eval(), a


@pytest.fixture
def helix_ctx(helix_pair_pdbs):
    from confdpo.structure import load_complex, union_numbering
    pre, post = helix_pair_pdbs
    grid = union_numbering(load_complex(pre, ["A"])["A"], load_complex(post, ["A"])["A"])
    seqs = [HELIX_SEQ, "A" + HELIX_SEQ[1:], HELIX_SEQ[:11] + "W" + HELIX_SEQ[12:]]
    return pre, post, grid, seqs


def test_trimer_context_changes_the_differential(model_alphabet, helix_ctx):
    model, alphabet = model_alphabet
    pre, post, grid, seqs = helix_ctx
    out = D.context_ablation(model, alphabet, pre, post, grid, HELIX_SEQ, seqs, ["A"], ["A", "B"])
    assert out["delta_differential"].abs().max() > 1e-3, "context must matter if the model reads it"
    assert out["differential_ctx"].iloc[0] == pytest.approx(0.0, abs=1e-4), "WT normalizes to 0"
    assert out["differential_alone"].iloc[0] == pytest.approx(0.0, abs=1e-4)


def test_chain_averaging_is_the_mean_of_single_chain_scores(model_alphabet, helix_ctx):
    model, alphabet = model_alphabet
    pre, post, grid, seqs = helix_ctx
    kw = dict(model=model, alphabet=alphabet, pre_path=pre, post_path=post, grid=grid,
              wt_seq=HELIX_SEQ, seqs=seqs, all_chains=["A", "B"], use_context=True)
    a = D.score_with_context(target_chains=["A"], **kw)
    b = D.score_with_context(target_chains=["B"], **kw)
    ab = D.score_with_context(target_chains=["A", "B"], **kw)
    np.testing.assert_allclose(ab["differential"], (a["differential"] + b["differential"]) / 2, atol=1e-5)


def test_disagreeing_chain_sequence_is_refused(model_alphabet, helix_ctx):
    model, alphabet = model_alphabet
    pre, post, grid, seqs = helix_ctx
    wrong = "W" + HELIX_SEQ[1:]
    with pytest.raises(ValueError, match="disagrees"):
        D.score_with_context(model, alphabet, pre, post, grid, wrong, seqs, ["A"], ["A", "B"], True)
