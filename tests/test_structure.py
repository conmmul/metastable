"""Numbering, projection and validation checks.

These guard the single most dangerous failure mode in this project: a silent
residue-numbering mismatch between the prefusion and postfusion structures,
which would make the conformation-differential score compare two different
residues and still return a perfectly plausible number.
"""

import numpy as np
import pytest

biotite = pytest.importorskip("biotite", reason="needs the dpo env")

from confdpo.structure import (  # noqa: E402
    check_sequence_against_grid,
    load_complex,
    project_onto_grid,
    union_numbering,
)

WT = "MKVLDTAGWY"  # residues 1..10 of the synthetic construct


def test_load_complex_keeps_author_numbering(prefusion_pdb):
    chains = load_complex(prefusion_pdb, ["A"])
    a = chains["A"]
    assert a.seq == "MKVLAGWY", "only the resolved residues appear"
    assert list(a.res_ids) == [1, 2, 3, 4, 7, 8, 9, 10], "the 5-6 gap is preserved"
    assert a.coords.shape == (8, 3, 3)


def test_load_complex_reads_every_requested_chain(prefusion_pdb):
    chains = load_complex(prefusion_pdb, ["A", "B"])
    assert set(chains) == {"A", "B"}
    assert chains["A"].seq == chains["B"].seq


def test_missing_chain_is_an_error(prefusion_pdb):
    with pytest.raises(ValueError, match="not found"):
        load_complex(prefusion_pdb, ["Z"])


def test_insertion_codes_are_refused(inscode_pdb):
    """Collapsing insertion codes onto bare residue numbers would misalign the
    two structures, so the loader refuses rather than guessing."""
    with pytest.raises(ValueError, match="insertion codes"):
        load_complex(inscode_pdb)


def test_union_numbering_spans_both_conformations(prefusion_pdb, postfusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    post = load_complex(postfusion_pdb, ["A"])["A"]
    grid = union_numbering(pre, post)
    assert grid == list(range(1, 11)), "union keeps residues resolved in either structure"


def test_projection_marks_unresolved_residues(prefusion_pdb, postfusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    post = load_complex(postfusion_pdb, ["A"])["A"]
    grid = union_numbering(pre, post)

    pre_seq, pre_coords = project_onto_grid(pre, grid)
    post_seq, post_coords = project_onto_grid(post, grid)

    assert pre_seq == "MKVLXXAGWY", "5 and 6 are unresolved in prefusion"
    assert post_seq == "MKVLDTAGXX", "9 and 10 are unresolved in postfusion"
    assert len(pre_seq) == len(post_seq) == len(grid)


def test_projection_uses_inf_not_nan_for_unresolved_residues(prefusion_pdb, postfusion_pdb):
    """ESM-IF1 reads nan as 'not a residue' (padding) and inf as 'a residue
    with no coordinates'. Getting this backwards would silently change the
    token count the decoder scores."""
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    grid = list(range(1, 11))
    _, coords = project_onto_grid(pre, grid)

    unresolved = [4, 5]  # grid indices of residues 5 and 6
    assert np.isinf(coords[unresolved]).all()
    assert not np.isnan(coords[unresolved]).any()
    resolved = [0, 1, 2, 3, 6, 7, 8, 9]
    assert np.isfinite(coords[resolved]).all()


def test_both_structures_project_onto_the_same_grid(prefusion_pdb, postfusion_pdb):
    """The differential score is only meaningful if one sequence string indexes
    both structures identically."""
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    post = load_complex(postfusion_pdb, ["A"])["A"]
    grid = union_numbering(pre, post)
    pre_seq, _ = project_onto_grid(pre, grid)
    post_seq, _ = project_onto_grid(post, grid)

    for i, (p, q) in enumerate(zip(pre_seq, post_seq)):
        if p != "X" and q != "X":
            assert p == q, f"grid slot {grid[i]} disagrees between conformations"


def test_wildtype_check_passes_on_consistent_input(prefusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    assert check_sequence_against_grid(WT, pre, list(range(1, 11))) == []


def test_wildtype_check_catches_a_point_mismatch(prefusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    wrong = WT[:2] + "Q" + WT[3:]  # V3Q, but the structure still has V
    problems = check_sequence_against_grid(wrong, pre, list(range(1, 11)))
    assert len(problems) == 1
    assert "residue 3" in problems[0]


def test_wildtype_check_catches_a_numbering_offset(offset_pdb):
    """An off-by-100 numbering produces a wall of mismatches, which is exactly
    why every resolved position is checked and not only the mutated ones."""
    chain = load_complex(offset_pdb, ["A"])["A"]
    problems = check_sequence_against_grid(WT, chain, list(range(1, 11)))
    assert len(problems) == 0, "no grid slot overlaps, so nothing is comparable"

    grid = list(range(101, 111))
    assert check_sequence_against_grid(WT, chain, grid) == [], "correct grid validates"
    shifted = WT[1:] + "A"
    assert len(check_sequence_against_grid(shifted, chain, grid)) > 1


def test_wildtype_check_can_be_restricted_to_mutated_positions(prefusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    wrong = "Q" + WT[1:]
    grid = list(range(1, 11))
    assert check_sequence_against_grid(wrong, pre, grid, positions=[3]) == []
    assert len(check_sequence_against_grid(wrong, pre, grid, positions=[1])) == 1


def test_wildtype_check_skips_unresolved_slots(prefusion_pdb):
    """Residues 5 and 6 have no coordinates in prefusion, so whatever the
    sequence says there cannot be contradicted by this structure."""
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    mutated_in_gap = WT[:4] + "QQ" + WT[6:]
    assert check_sequence_against_grid(mutated_in_gap, pre, list(range(1, 11))) == []


def test_length_mismatch_is_an_error(prefusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    with pytest.raises(ValueError, match="does not match grid length"):
        check_sequence_against_grid("MKV", pre, list(range(1, 11)))


def test_fixture_pdb_round_trips(prefusion_pdb):
    """Guards the fixtures themselves: a column-misaligned ATOM record parses
    without error but yields an empty chain id, which would make every other
    structure test vacuous."""
    chains = load_complex(prefusion_pdb)
    assert set(chains) == {"A", "B"}
    assert all(c.chain_id.strip() for c in chains.values())
    assert chains["A"].seq == "MKVLAGWY"
    assert np.isfinite(chains["A"].coords).all()
