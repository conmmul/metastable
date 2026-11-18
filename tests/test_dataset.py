"""Assembly construction, declared-difference policy, and dataset assembly."""

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biotite", reason="needs the dpo env")

from conftest import HELIX_SEQ, _helix_file, ideal_helix, write_pdb  # noqa: E402
from confdpo.data import aggregate_replicates, consensus_wt, structure_differences  # noqa: E402
from confdpo.dataset import AssemblySpec, DataSpec, conformation_rmsd, load_dataset  # noqa: E402
from confdpo.structure import (  # noqa: E402
    ChainStructure, clip_chain, load_complex, load_protomers, merge_chains, parse_biomt,
    span_numbering,
)


def cs(chain, nums, seq):
    n = len(nums)
    return ChainStructure(chain, np.array(nums), seq, np.zeros((n, 3, 3), np.float32))


# ------------------------------------------------------------------ BIOMT
def with_biomt(path, ops):
    lines = ["REMARK 350 BIOMOLECULE: 1", "REMARK 350 APPLY THE FOLLOWING TO CHAINS: A"]
    for i, (R, t) in enumerate(ops, 1):
        for r in range(3):
            lines.append(f"REMARK 350   BIOMT{r + 1}   {i}  " + "  ".join(f"{x:9.6f}" for x in R[r]) + f"  {t[r]:14.5f}")
    body = open(path).read()
    open(path, "w").write("\n".join(lines) + "\n" + body)


def test_parse_biomt_and_transformed_copies(tmp_path):
    p = write_pdb(tmp_path / "x.pdb", {"A": [(1, "M", np.array([[0., 0, 0], [1.5, 0, 0], [3, 0, 0]])),
                                              (2, "K", np.array([[3., 1, 0], [4.5, 1, 0], [6, 1, 0]]))]})
    Rz = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
    ops = [(np.eye(3), np.zeros(3)), (Rz, np.array([10., 0, 0]))]
    with_biomt(p, ops)
    parsed = parse_biomt(p)
    assert len(parsed) == 2 and np.allclose(parsed[1][0], Rz) and np.allclose(parsed[1][1], [10, 0, 0])

    prot = load_protomers(p, {"P": ["A"]}, biomt_ops=[0, 1])
    assert set(prot) == {"P0", "P1"}
    assert np.allclose(prot["P0"].coords, load_complex(p)["A"].coords)
    expect = load_complex(p)["A"].coords @ Rz.T + np.array([10., 0, 0])
    assert np.allclose(prot["P1"].coords, expect, atol=1e-4)


def test_biomt_requires_one_group_and_valid_index(tmp_path):
    p = write_pdb(tmp_path / "x.pdb", {"A": [(1, "M"), (2, "K")], "B": [(1, "M"), (2, "K")]})
    with_biomt(p, [(np.eye(3), np.zeros(3))])
    with pytest.raises(ValueError, match="exactly one"):
        load_protomers(p, {"P": ["A"], "Q": ["B"]}, biomt_ops=[0])
    with pytest.raises(ValueError, match="out of range"):
        load_protomers(p, {"P": ["A"]}, biomt_ops=[5])


def test_missing_biomt_is_an_error(prefusion_pdb):
    with pytest.raises(ValueError, match="no REMARK 350"):
        parse_biomt(prefusion_pdb)


# ------------------------------------------------------------ merge / grid
def test_merge_orders_by_residue_and_refuses_overlap():
    m = merge_chains([cs("B", [10, 11], "KL"), cs("A", [1, 2], "MV")], "P")
    assert list(m.res_ids) == [1, 2, 10, 11] and m.seq == "MVKL"
    with pytest.raises(ValueError, match="share residue numbers"):
        merge_chains([cs("A", [1, 2], "MV"), cs("B", [2, 3], "VK")], "P")


def test_span_numbering_keeps_the_gap_as_slots():
    g = span_numbering(cs("A", [1, 2, 3, 40, 41], "MKVLA"))
    assert g == list(range(1, 42)), "residues 4-39 stay as unresolved slots"


def test_clip_chain():
    c = clip_chain(cs("A", [1, 2, 3, 4], "MKVL"), 2, 3)
    assert list(c.res_ids) == [2, 3] and c.seq == "KV" and c.coords.shape == (2, 3, 3)
    with pytest.raises(ValueError):
        clip_chain(cs("A", [1, 2], "MK"), 5, 9)


# ------------------------------------------- declared-difference strictness
def test_undeclared_difference_raises_declared_is_resolved():
    pre, post = cs("A", [1, 2, 3], "MKV"), cs("A", [1, 2, 3], "MCV")
    grid = [1, 2, 3]
    assert structure_differences(pre, post, grid) == [(2, "K", "C")]
    with pytest.raises(ValueError, match="not declared"):
        consensus_wt(pre, post, grid)
    assert consensus_wt(pre, post, grid, [2], "post") == "MCV"
    assert consensus_wt(pre, post, grid, [2], "pre") == "MKV"


def test_declaration_must_match_the_files():
    pre = post = cs("A", [1, 2, 3], "MKV")
    with pytest.raises(ValueError, match="structures agree there"):
        consensus_wt(pre, post, [1, 2, 3], [2], "post")
    with pytest.raises(ValueError, match="prefer"):
        consensus_wt(cs("A", [1], "M"), cs("A", [1], "M"), [1], [1], None)


def test_slots_resolved_in_neither_are_x():
    assert consensus_wt(cs("A", [1, 4], "MV"), cs("A", [1, 4], "MV"), [1, 2, 3, 4]) == "MXXV"


# ------------------------------------------------------------- replicates
def test_aggregate_replicates():
    t = pd.DataFrame({"variant": ["A1V", "A1V", "K2R", "A1V"], "label": [1.0, 3.0, 5.0, 2.0]})
    a = aggregate_replicates(t).set_index("variant")
    assert a.loc["A1V", "label"] == pytest.approx(2.0) and a.loc["A1V", "n_reps"] == 3
    assert a.loc["K2R", "n_reps"] == 1 and np.isnan(a.loc["K2R", "label_sd"])
    assert aggregate_replicates(t, how="median").set_index("variant").loc["A1V", "label"] == 2.0


# --------------------------------------------------- end-to-end, synthetic
def make_spec(tmp_path, pre_turn=100.0, post_turn=92.0, **kw):
    pre = _helix_file(tmp_path / "pre.pdb", pre_turn, {9, 10})
    post = _helix_file(tmp_path / "post.pdb", post_turn, {20, 21})
    rows = [("V3Q", 1.2), ("V3Q", 0.8), ("L4A", 0.2), ("W9A", 0.4), ("T6S", 0.7), ("M1K", 0.1)]
    wt = HELIX_SEQ
    rows = [(f"{wt[int(m[1:-1]) - 1]}{m[1:-1]}{m[-1]}", v) for m, v in rows]
    pd.DataFrame(rows, columns=["mutation", "ratio"]).to_csv(tmp_path / "v.csv", index=False)
    return DataSpec(
        variants=str(tmp_path / "v.csv"),
        pre=AssemblySpec(pre, {"P0": ["A"], "P1": ["B"]}),
        post=AssemblySpec(post, {"P0": ["A"], "P1": ["B"]}),
        min_conformation_rmsd=0.0, **kw,
    )


def test_synthetic_dataset_end_to_end(tmp_path):
    ds = load_dataset(make_spec(tmp_path))
    f = ds.frame
    assert len(f) == 4, "replicate collapsed (5 unique), the one resolved only in 'post' (W9) dropped"
    assert len(ds.dropped) == 1 and "not resolved in both" in ds.dropped.iloc[0]["reason"]
    assert f.set_index("variant").loc["V3Q", "ratio"] == pytest.approx(1.0)
    assert f.set_index("variant").loc["V3Q", "n_reps"] == 2
    assert f["label"].tolist() == pytest.approx((f["ratio"] - 0.5).tolist())
    assert ds.both_resolved.sum() == 20 and ds.wt_seq == HELIX_SEQ
    assert f["seq"].iloc[0][2] == "Q" and len(f["seq"].iloc[0]) == 24


def test_log_label_mode_drops_nonpositive_ratio(tmp_path):
    spec = make_spec(tmp_path, label_mode="log")
    pd.DataFrame({"mutation": ["V3Q", "L4A"], "ratio": [0.0, 0.5]}).to_csv(spec.variants, index=False)
    ds = load_dataset(spec)
    assert np.isfinite(ds.frame["label"]).all()


def test_identical_conformations_are_refused(tmp_path):
    spec = make_spec(tmp_path, post_turn=100.0)
    spec.min_conformation_rmsd = 3.0
    with pytest.raises(ValueError, match="same conformation"):
        load_dataset(spec)


def test_conformation_rmsd_is_zero_for_identical_and_positive_otherwise(tmp_path):
    a = load_complex(_helix_file(tmp_path / "a.pdb", 100.0, set()), ["A"])["A"]
    b = load_complex(_helix_file(tmp_path / "b.pdb", 100.0, set()), ["A"])["A"]
    c = load_complex(_helix_file(tmp_path / "c.pdb", 80.0, set()), ["A"])["A"]
    assert conformation_rmsd(a, b) < 1e-3 and conformation_rmsd(a, c) > 1.0


# ------------------------------------------------------- real data (if present)
SPEC = os.path.join(os.path.dirname(__file__), "..", "configs", "rsvf_data.yaml")
ROOT = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "inputs", "4MMT.pdb")), reason="inputs/ not present")
def test_rsvf_dataset_matches_hand_analysis():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        ds = load_dataset(DataSpec.from_yaml(SPEC))
    finally:
        os.chdir(cwd)
    assert ds.protomers == ["P0", "P1", "P2"]
    assert (ds.grid[0], ds.grid[-1], len(ds.grid)) == (26, 513, 488)
    assert ds.wt_seq.count("X") == 38, "99-136 unresolved in both"
    assert [d[0] for d in ds.validation.differences] == [155, 190, 207, 290]
    assert len(ds.frame) == 769 and len(ds.dropped) == 193
    assert {p for ps in ds.frame.positions for p in ps}.isdisjoint(set(range(99, 154)) | {148, 149})
    assert int(ds.frame.flag_stabilizer_site.sum()) == 10
    assert "44." in ds.report() or "4" in ds.report().split("RMSD after superposition:")[1][:6]
    from confdpo.evaluation import assign_folds
    pos = [ps[0] for ps in ds.frame.positions]
    folds = assign_folds(pos, 5, 0)
    assert pd.Series(folds).groupby(pos).nunique().max() == 1, "a position was split across folds"
    for v, ps, seq in zip(ds.frame.variant, ds.frame.positions, ds.frame.seq):
        assert seq[ps[0] - 26] == v[-1] and ds.wt_seq[ps[0] - 26] == v[0]
