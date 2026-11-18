"""One-call dataset construction from a spec file.

A spec names the variant table, the two structures and how each one is turned
into a trimer of merged protomers, and the label convention. `load_dataset`
returns everything Phase 1-3 need: the validated variant frame, the shared
residue grid, the wild-type sequence on that grid, the mask of residues
resolved in both structures, and the two trimers as {protomer: ChainStructure}.

Nothing here decides modelling questions. Choices that depend on what the
measurement means (label transform, treatment of ratios outside [0, 1]) are
explicit spec fields, recorded in the output, and default to the least
destructive option.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .data import ValidationResult, aggregate_replicates, validate_variants
from .structure import ChainStructure, clip_chain, load_protomers, span_numbering

__all__ = ["AssemblySpec", "DataSpec", "Dataset", "load_dataset"]


@dataclass
class AssemblySpec:
    path: str
    groups: Dict[str, List[str]]  # protomer name -> file chains
    biomt_ops: Optional[List[int]] = None  # build the trimer from symmetry operators
    model: int = 1  # which MODEL block of the file


@dataclass
class DataSpec:
    variants: str
    pre: AssemblySpec
    post: AssemblySpec
    variant_col: str = "mutation"
    ratio_col: str = "ratio"
    offset: int = 0
    wt_ratio: float = 0.5
    label_mode: str = "linear"  # "linear": ratio - wt_ratio ; "log": log(ratio / wt_ratio)
    replicates: str = "mean"
    allowed_differences: List[int] = field(default_factory=list)
    prefer: Optional[str] = None
    max_offgrid_frac: float = 0.25
    min_conformation_rmsd: float = 3.0  # refuse a 'pre'/'post' pair this similar
    residue_range: Optional[List[int]] = None  # [lo, hi]: clip both structures to the native construct

    @classmethod
    def from_yaml(cls, path: str) -> "DataSpec":
        import yaml

        with open(path) as fh:
            d = yaml.safe_load(fh)
        d["pre"], d["post"] = AssemblySpec(**d["pre"]), AssemblySpec(**d["post"])
        return cls(**d)


@dataclass
class Dataset:
    spec: DataSpec
    frame: pd.DataFrame  # cleaned variants: variant, ratio, label, seq, positions, n_reps, ...
    dropped: pd.DataFrame
    grid: List[int]
    wt_seq: str
    both_resolved: np.ndarray
    pre: Dict[str, ChainStructure]
    post: Dict[str, ChainStructure]
    protomers: List[str]
    validation: ValidationResult
    notes: List[str]

    def report(self) -> str:
        return "\n".join(self.notes + [self.validation.report()])

    def structure_inputs(self, target: str, context: bool = True):
        """(pre, post) StructureInputs scoring `target` with the other protomers
        as context (or alone)."""
        from .scoring import prepare_structure

        ctx = [p for p in self.protomers if p != target] if context else []
        return (
            prepare_structure(self.pre, self.grid, target, ctx, name=f"pre:{target}:{int(context)}"),
            prepare_structure(self.post, self.grid, target, ctx, name=f"post:{target}:{int(context)}"),
        )


def _build(asm: AssemblySpec, residue_range=None) -> Dict[str, ChainStructure]:
    out = load_protomers(asm.path, asm.groups, asm.biomt_ops, asm.model)
    if residue_range is not None:
        out = {k: clip_chain(v, *residue_range) for k, v in out.items()}
    return out


def conformation_rmsd(a: ChainStructure, b: ChainStructure) -> float:
    """CA RMSD after optimal superposition over residues both chains resolve."""
    ia, ib = a.residue_map(), b.residue_map()
    shared = [r for r in ia if r in ib]
    P = np.array([a.coords[ia[r], 1] for r in shared], dtype=float)
    Q = np.array([b.coords[ib[r], 1] for r in shared], dtype=float)
    ok = np.isfinite(P).all(1) & np.isfinite(Q).all(1)
    P, Q = P[ok] - P[ok].mean(0), Q[ok] - Q[ok].mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return float(np.sqrt((((P @ (U @ D @ Vt)) - Q) ** 2).sum(1).mean()))


def _check_protomers_agree(asm: Dict[str, ChainStructure], label: str) -> None:
    ref = None
    for name, c in asm.items():
        if ref is None:
            ref, ref_name = c, name
            continue
        ia, ib = ref.residue_map(), c.residue_map()
        bad = [r for r in ia if r in ib and ref.seq[ia[r]] != c.seq[ib[r]]]
        if bad:
            raise ValueError(f"{label}: protomers {ref_name} and {name} differ in sequence at {bad[:5]}")


def load_dataset(spec: DataSpec) -> Dataset:
    pre, post = _build(spec.pre, spec.residue_range), _build(spec.post, spec.residue_range)
    if sorted(pre) != sorted(post):
        raise ValueError(f"pre has protomers {sorted(pre)} but post has {sorted(post)}")
    protomers = sorted(pre)
    ref = protomers[0]
    _check_protomers_agree(pre, "prefusion")
    _check_protomers_agree(post, "postfusion")
    grid = span_numbering(*pre.values(), *post.values())
    notes: List[str] = []

    rmsd = conformation_rmsd(pre[ref], post[ref])
    if rmsd < spec.min_conformation_rmsd:
        raise ValueError(
            f"prefusion and postfusion protomers superpose at {rmsd:.2f} A CA RMSD, below "
            f"{spec.min_conformation_rmsd} A: they are essentially the same conformation. "
            "The 'post' structure is probably the wrong file, model or chains."
        )
    notes.append(f"pre vs post protomer CA RMSD after superposition: {rmsd:.1f} A")

    raw = pd.read_csv(spec.variants, encoding="utf-8-sig")
    for col in (spec.variant_col, spec.ratio_col):
        if col not in raw.columns:
            raise ValueError(f"column {col!r} not in {spec.variants}; have {list(raw.columns)}")
    raw = raw.rename(columns={spec.variant_col: "variant", spec.ratio_col: "ratio"})
    notes.append(f"{len(raw)} rows read from {os.path.basename(spec.variants)}")

    agg = aggregate_replicates(raw, "variant", "ratio", spec.replicates)
    n_rep = int((agg["n_reps"] > 1).sum())
    notes.append(f"{len(agg)} unique variants ({n_rep} had replicate rows, collapsed by {spec.replicates})")

    gt1 = int((agg["ratio"] > 1).sum())
    notes.append(f"{gt1} variants have ratio > 1 (kept; flagged as flag_ratio_gt1)")

    if spec.label_mode == "linear":
        agg["label"] = agg["ratio"] - spec.wt_ratio
    elif spec.label_mode == "log":
        nonpos = agg["ratio"] <= 0
        if nonpos.any():
            notes.append(f"{int(nonpos.sum())} variants with ratio <= 0 get a non-finite log label and are dropped")
        with np.errstate(divide="ignore", invalid="ignore"):
            agg["label"] = np.log(agg["ratio"] / spec.wt_ratio)
    else:
        raise ValueError(f"label_mode must be 'linear' or 'log', got {spec.label_mode!r}")

    res = validate_variants(
        agg, pre[ref], post[ref], grid, offset=spec.offset,
        max_offgrid_frac=spec.max_offgrid_frac,
        allowed_differences=spec.allowed_differences, prefer=spec.prefer,
    )
    # A residue counts as resolved only if every protomer of both structures has it:
    # each protomer is scored as the target in turn, and scores are averaged.
    every = [set(int(r) for r in c.res_ids) for c in [*pre.values(), *post.values()]]
    resolved_all = set.intersection(*every)
    both_all = np.array([r in resolved_all for r in grid])
    keep = [all(p in resolved_all for p in ps) for ps in res.clean["positions"]]
    extra = res.clean[[not k for k in keep]]
    dropped = pd.concat([
        res.dropped,
        pd.DataFrame({"index": extra["index"], "variant": extra["variant"],
                      "reason": "mutated position not resolved in every protomer of both structures"}),
    ], ignore_index=True)
    res.clean = res.clean[keep].reset_index(drop=True)
    res.dropped, res.both_resolved = dropped, both_all
    clean = res.clean.drop(columns=["label"]).merge(
        agg[["variant", "ratio", "label", "n_reps", "label_sd"]], on="variant", how="left"
    )
    clean["flag_ratio_gt1"] = clean["ratio"] > 1
    allowed = set(spec.allowed_differences)
    clean["flag_stabilizer_site"] = [bool(set(p) & allowed) for p in clean["positions"]]
    return Dataset(spec, clean, dropped, grid, res.wt_seq, both_all,
                   pre, post, protomers, res, notes)
