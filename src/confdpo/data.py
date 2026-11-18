"""Variant table validation against the prefusion/postfusion structure pair.

Input: a table with a mutation string per variant (e.g. "A123V" or
"A123V:K45R", wild-type residue, author residue number, mutant residue) and a
scalar label. Output: a cleaned table carrying the full variant sequence on the
shared residue grid, plus an explicit record of every variant dropped and why.

Policy, from the project brief: a variant is scored only if every mutated
position is resolved in BOTH structures, and the wild-type residue at every
mutated position matches what both structures say. Mismatches raise rather than
drop, because a wall of WT mismatches means a numbering offset, and dropping
those rows would hide the problem instead of surfacing it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .structure import ChainStructure

__all__ = ["Mutation", "parse_variant", "consensus_wt", "structure_differences",
           "aggregate_replicates", "validate_variants", "ValidationResult"]

_MUT = re.compile(r"^([A-Z])(-?\d+)([A-Z])$")
AA = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class Mutation:
    wt: str
    pos: int  # author residue number
    mut: str


def parse_variant(text: str, offset: int = 0) -> List[Mutation]:
    """Parse "A123V:K45R" into mutations. `offset` is added to every position
    to convert from the CSV's numbering to the structure's author numbering.
    "wt" (any case) or an empty string means the wild type."""
    text = str(text).strip()
    if text == "" or text.lower() == "wt":
        return []
    muts = []
    for tok in re.split(r"[:,;]", text):
        m = _MUT.match(tok.strip())
        if m is None:
            raise ValueError(f"cannot parse mutation {tok!r} in variant {text!r}")
        wt, pos, mut = m.group(1), int(m.group(2)) + offset, m.group(3)
        if wt not in AA or mut not in AA:
            raise ValueError(f"non-standard residue in {tok!r}")
        muts.append(Mutation(wt, pos, mut))
    positions = [m.pos for m in muts]
    if len(set(positions)) != len(positions):
        raise ValueError(f"variant {text!r} mutates the same position twice")
    return muts


def structure_differences(
    pre: ChainStructure, post: ChainStructure, grid: Sequence[int]
) -> List[Tuple[int, str, str]]:
    """(residue number, prefusion residue, postfusion residue) wherever both
    structures resolve a residue and disagree on its identity."""
    ipre, ipost = pre.residue_map(), post.residue_map()
    return [
        (int(r), pre.seq[ipre[r]], post.seq[ipost[r]])
        for r in grid
        if r in ipre and r in ipost and pre.seq[ipre[r]] != post.seq[ipost[r]]
    ]


def consensus_wt(
    pre: ChainStructure,
    post: ChainStructure,
    grid: Sequence[int],
    allowed_differences: Sequence[int] = (),
    prefer: Optional[str] = None,
) -> str:
    """Wild-type sequence on the grid from the two structures.

    Where both resolve a residue they must agree, unless the position is
    declared in `allowed_differences`, in which case the residue from the
    structure named by `prefer` ("pre" or "post") is used. The declaration must
    be exact: a declared position where the structures actually agree, or an
    undeclared disagreement, both raise. That keeps an expected difference
    (e.g. engineered stabilizing substitutions in a prefusion-stabilized
    construct, where the assay uses the native residue) from masking an
    unexpected one such as a misnumbered file.

    Slots resolved in only one structure take that structure's residue; slots
    resolved in neither are 'X' (unknown, no coordinates).
    """
    allowed = {int(p) for p in allowed_differences}
    if allowed and prefer not in ("pre", "post"):
        raise ValueError("allowed_differences needs prefer='pre' or prefer='post'")
    diffs = {r: (a, b) for r, a, b in structure_differences(pre, post, grid)}
    undeclared = sorted(set(diffs) - allowed)
    if undeclared:
        r = undeclared[0]
        raise ValueError(
            f"{len(undeclared)} residues differ between the structures and are not declared "
            f"(first: {r}: prefusion {diffs[r][0]!r}, postfusion {diffs[r][1]!r}). If these are "
            "expected (engineered substitutions), pass them as allowed_differences with `prefer`; "
            "otherwise check chain choice and numbering."
        )
    unobserved = sorted(allowed - set(diffs))
    if unobserved:
        raise ValueError(
            f"declared differences at {unobserved} but the structures agree there; "
            "the declaration does not match the files"
        )
    ipre, ipost = pre.residue_map(), post.residue_map()
    out = []
    for r in grid:
        a = pre.seq[ipre[r]] if r in ipre else None
        b = post.seq[ipost[r]] if r in ipost else None
        if int(r) in allowed:
            out.append(a if prefer == "pre" else b)
        else:
            out.append(a or b or "X")
    return "".join(out)


def aggregate_replicates(
    table: pd.DataFrame, variant_col: str = "variant", label_col: str = "label", how: str = "mean"
) -> pd.DataFrame:
    """Collapse repeated measurements of one variant into one row.

    Repeated rows of the same sequence must not reach pair construction or the
    train/validation split as separate items: a pair of two reads of one
    variant has an identical sequence on both sides and teaches nothing, and
    reads of one variant split across folds would leak. Adds n_reps and
    label_sd (NaN for single reads).
    """
    if how not in ("mean", "median"):
        raise ValueError("how must be 'mean' or 'median'")
    g = table.groupby(variant_col, sort=False)[label_col]
    out = pd.DataFrame({
        variant_col: list(g.groups),
        label_col: (g.mean() if how == "mean" else g.median()).to_numpy(),
        "n_reps": g.size().to_numpy(),
        "label_sd": g.std(ddof=1).to_numpy(),
    })
    return out


@dataclass
class ValidationResult:
    clean: pd.DataFrame
    dropped: pd.DataFrame
    wt_seq: str
    grid: List[int]
    both_resolved: np.ndarray  # bool per grid slot
    differences: Optional[List[Tuple[int, str, str]]] = None  # pre/post identity differences

    def report(self) -> str:
        n_in = len(self.clean) + len(self.dropped)
        lines = [f"{n_in} variants in, {len(self.clean)} kept, {len(self.dropped)} dropped"]
        if len(self.dropped):
            for reason, n in self.dropped["reason"].value_counts().items():
                lines.append(f"  dropped {n:>5d}: {reason}")
        lines.append(
            f"grid {len(self.grid)} slots; resolved in both structures: "
            f"{int(self.both_resolved.sum())}"
        )
        if self.differences:
            lines.append("  pre/post identity differences (native residue used): "
                         + ", ".join(f"{r}:{a}->{b}" for r, a, b in self.differences))
        return "\n".join(lines)


def validate_variants(
    table: pd.DataFrame,
    pre: ChainStructure,
    post: ChainStructure,
    grid: Sequence[int],
    variant_col: str = "variant",
    label_col: str = "label",
    offset: int = 0,
    max_wt_mismatch_frac: float = 0.0,
    max_offgrid_frac: float = 0.25,
    allowed_differences: Sequence[int] = (),
    prefer: Optional[str] = None,
) -> ValidationResult:
    """Validate a variant table; see module docstring for the policy."""
    for col in (variant_col, label_col):
        if col not in table.columns:
            raise ValueError(f"column {col!r} not in table; have {list(table.columns)}")

    grid = [int(g) for g in grid]
    gridset = set(grid)
    wt_seq = consensus_wt(pre, post, grid, allowed_differences, prefer)
    slot = {r: i for i, r in enumerate(grid)}
    ipre, ipost = pre.residue_map(), post.residue_map()
    both = np.array([r in ipre and r in ipost for r in grid])

    kept, dropped, wt_bad = [], [], []
    for idx, row in table.iterrows():
        label = row[label_col]
        try:
            muts = parse_variant(row[variant_col], offset)
        except ValueError as exc:
            dropped.append({"index": idx, "variant": row[variant_col], "reason": f"unparseable: {exc}"})
            continue
        if not np.isfinite(label):
            dropped.append({"index": idx, "variant": row[variant_col], "reason": "non-finite label"})
            continue
        off_grid = [m.pos for m in muts
                    if m.pos not in gridset or wt_seq[slot[m.pos]] == "X"]
        if off_grid:
            dropped.append({"index": idx, "variant": row[variant_col],
                            "reason": "position absent from both structures"})
            continue
        # WT identity against every structure that resolves the position.
        bad = [m for m in muts if wt_seq[slot[m.pos]] != m.wt]
        if bad:
            wt_bad.append((idx, row[variant_col], bad[0], wt_seq[slot[bad[0].pos]]))
            continue
        unresolved = [m.pos for m in muts if not both[slot[m.pos]]]
        if unresolved:
            only = "prefusion" if all(p in ipre for p in unresolved) else (
                "postfusion" if all(p in ipost for p in unresolved) else "mixed")
            dropped.append({"index": idx, "variant": row[variant_col],
                            "reason": f"mutated position not resolved in both structures (resolved only in {only})"})
            continue
        seq = list(wt_seq)
        for m in muts:
            seq[slot[m.pos]] = m.mut
        kept.append({"index": idx, "variant": row[variant_col], "label": float(label),
                     "n_mut": len(muts), "positions": tuple(m.pos for m in muts),
                     "seq": "".join(seq)})

    n_rows = len(table)
    n_off = sum(1 for d in dropped if d["reason"] == "position absent from both structures")
    if n_off > max_offgrid_frac * max(n_rows, 1):
        raise ValueError(
            f"{n_off}/{n_rows} variants mutate positions absent from both structures "
            f"(grid spans {grid[0]}-{grid[-1]}). A whole-table miss like this almost always "
            f"means a numbering offset; re-run with the correct `offset`, or raise "
            f"`max_offgrid_frac` if these are genuinely disordered residues."
        )
    if wt_bad and len(wt_bad) > max_wt_mismatch_frac * max(n_rows, 1):
        idx, v, m, found = wt_bad[0]
        raise ValueError(
            f"{len(wt_bad)}/{n_rows} variants have a wild-type residue that disagrees with "
            f"the structures (first: row {idx} {v!r}: table says {m.wt!r} at {m.pos}, "
            f"structures say {found!r}). This usually means a numbering offset; "
            f"re-run with the correct `offset`."
        )
    for idx, v, m, found in wt_bad:
        dropped.append({"index": idx, "variant": v,
                        "reason": f"WT mismatch at {m.pos} (table {m.wt}, structure {found})"})

    clean = pd.DataFrame(kept)
    if len(clean):
        wt_rows = clean["n_mut"] == 0
        clean["is_wt"] = wt_rows
    return ValidationResult(
        clean=clean,
        dropped=pd.DataFrame(dropped, columns=["index", "variant", "reason"]),
        wt_seq=wt_seq, grid=grid, both_resolved=both,
        differences=structure_differences(pre, post, grid),
    )
