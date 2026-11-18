import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biotite", reason="needs the dpo env")

from confdpo.data import consensus_wt, parse_variant, validate_variants  # noqa: E402
from confdpo.structure import load_complex, union_numbering  # noqa: E402


@pytest.fixture
def pair(prefusion_pdb, postfusion_pdb):
    pre = load_complex(prefusion_pdb, ["A"])["A"]
    post = load_complex(postfusion_pdb, ["A"])["A"]
    return pre, post, union_numbering(pre, post)


def run(pair, rows, **kw):
    pre, post, grid = pair
    df = pd.DataFrame(rows, columns=["variant", "label"])
    return validate_variants(df, pre, post, grid, **kw)


def test_parse_single_and_multi():
    assert parse_variant("A7V")[0].pos == 7
    assert [m.pos for m in parse_variant("A7V:G8W")] == [7, 8]
    assert parse_variant("wt") == []
    assert parse_variant("A7V", offset=3)[0].pos == 10


def test_parse_rejects_garbage_and_duplicates():
    with pytest.raises(ValueError):
        parse_variant("7V")
    with pytest.raises(ValueError, match="twice"):
        parse_variant("A7V:A7G")


def test_consensus_wt_covers_union(pair):
    assert consensus_wt(*pair) == "MKVLDTAGWY"


def test_conflicting_structures_are_an_error(pair):
    pre, post, grid = pair
    from confdpo.structure import ChainStructure
    bad = ChainStructure("A", post.res_ids, "MKVQDTAG", post.coords)
    with pytest.raises(ValueError, match="not declared"):
        consensus_wt(pre, bad, grid)


def test_valid_variant_builds_full_sequence(pair):
    r = run(pair, [("A7V", 1.0)])
    assert r.clean.iloc[0]["seq"] == "MKVLDTVGWY"


def test_position_resolved_in_one_structure_is_dropped_and_reported(pair):
    # 5 (D) only in postfusion, 9 (W) only in prefusion.
    r = run(pair, [("D5A", 1.0), ("W9A", 0.5), ("A7V", 0.2)])
    assert len(r.clean) == 1
    assert len(r.dropped) == 2
    assert r.dropped["reason"].str.contains("not resolved in both").all()
    assert "2 dropped" in r.report()


def test_multimutant_dropped_if_any_site_unresolved(pair):
    r = run(pair, [("A7V:D5A", 1.0)])
    assert len(r.clean) == 0 and len(r.dropped) == 1


def test_numbering_offset_raises_not_drops(pair):
    rows = [("A107V", 1.0), ("G108W", 0.0), ("K102R", 0.3)]
    with pytest.raises(ValueError, match="numbering offset"):
        run(pair, rows)
    r = run(pair, rows, offset=-100)
    assert len(r.clean) == 3


def test_single_wt_mismatch_raises_by_default(pair):
    with pytest.raises(ValueError, match="disagrees"):
        run(pair, [("A7V", 1.0), ("K7V", 0.0)])


def test_tolerated_wt_mismatch_is_dropped_with_reason(pair):
    r = run(pair, [("A7V", 1.0), ("K7V", 0.0)] + [("A7G", 0.1)] * 8, max_wt_mismatch_frac=0.2)
    assert len(r.clean) == 9 and r.dropped["reason"].str.startswith("WT mismatch").sum() == 1


def test_nonfinite_label_and_missing_position_dropped(pair):
    r = run(pair, [("A7V", float("nan")), ("A50V", 1.0)], max_offgrid_frac=0.9)
    assert set(r.dropped["reason"]) == {"non-finite label", "position absent from both structures"}


def test_missing_columns_error(pair):
    pre, post, grid = pair
    with pytest.raises(ValueError, match="not in table"):
        validate_variants(pd.DataFrame({"x": [1]}), pre, post, grid)
