"""Backbone loading and pre/post residue-numbering alignment.

The conformation-differential score compares log p(y | X_pre) with
log p(y | X_post) for the *same* sequence string y. That is only meaningful if
both structures are projected onto one common residue grid, so that the decoder
predicts the same tokens at the same indices in both passes. Prefusion and
postfusion structures of a class I fusion protein routinely resolve different
residues, so this module makes the grid explicit rather than relying on
whatever order residues happen to appear in each file.

The grid is a list of author residue numbers. A structure is projected onto it
by placing its resolved residues at their numbered slots and filling the rest
with 'X' in the sequence and +inf in the coordinates. That is the convention
ESM-IF1 itself uses: CoordBatchConverter derives
``padding_mask = isnan(coords)`` and ``coord_mask = isfinite(coords)``, so inf
means "this residue exists in the sequence but has no coordinates" while nan
means "not a residue at all". Upstream's score.py does the same thing in
add_masked_coords; this is a non-mutating, numbering-aware version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "ChainStructure",
    "load_complex",
    "union_numbering",
    "project_onto_grid",
    "check_sequence_against_grid",
    "parse_biomt",
    "merge_chains",
    "load_protomers",
    "span_numbering",
    "resolve_chains",
    "clip_chain",
    "restrict_chain",
]


@dataclass(frozen=True)
class ChainStructure:
    """Backbone of one chain, as resolved in one structure file.

    Attributes:
        chain_id: author chain identifier.
        res_ids: author residue numbers of the resolved residues, ascending.
        seq: one-letter sequence of the resolved residues, same length as res_ids.
        coords: (L, 3, 3) array of N, CA, C coordinates for those residues.
            May contain nan where an individual backbone atom is missing, which
            is what esm's get_atom_coords_residuewise emits.
    """

    chain_id: str
    res_ids: np.ndarray
    seq: str
    coords: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.res_ids)
        if len(self.seq) != n:
            raise ValueError(f"chain {self.chain_id}: {n} res_ids but {len(self.seq)} residues in seq")
        if self.coords.shape != (n, 3, 3):
            raise ValueError(
                f"chain {self.chain_id}: coords shape {self.coords.shape}, expected {(n, 3, 3)}"
            )

    def residue_map(self) -> Dict[int, int]:
        """author residue number -> index into seq/coords."""
        return {int(r): i for i, r in enumerate(self.res_ids)}


def load_complex(
    pdb_path: str,
    chains: Optional[Sequence[str]] = None,
    model: int = 1,
) -> Dict[str, ChainStructure]:
    """Load backbone coordinates and author numbering for each chain.

    Mirrors esm.inverse_folding.util.load_structure (model 1, backbone atoms
    only) and score_complex.py's hetero-atom filter, but additionally keeps the
    author residue numbers, which esm discards.

    Raises if any residue carries a non-blank insertion code: collapsing
    insertion codes onto bare residue numbers would silently misalign the two
    structures, and this project cannot tolerate that.
    """
    import biotite.structure as bs
    from esm.inverse_folding.util import get_atom_coords_residuewise

    structure = _read_structure(pdb_path, model)
    structure = structure[bs.filter_backbone(structure)]
    structure = structure[~structure.hetero]

    ins = getattr(structure, "ins_code", None)
    if ins is not None:
        bad = sorted({str(c) for c in np.unique(ins) if str(c).strip()})
        if bad:
            raise ValueError(
                f"{pdb_path}: residues carry insertion codes {bad}. Renumber the "
                "file, or extend this loader to key the grid on (res_id, ins_code)."
            )

    available = [str(c) for c in bs.get_chains(structure)]
    wanted = [str(c) for c in (chains if chains is not None else available)]
    missing = [c for c in wanted if c not in available]
    if missing:
        raise ValueError(f"{pdb_path}: chains {missing} not found; file has {available}")

    out: Dict[str, ChainStructure] = {}
    for chain_id in wanted:
        chain = structure[structure.chain_id == chain_id]
        if chain.array_length() == 0:
            raise ValueError(f"{pdb_path}: chain {chain_id} has no backbone atoms")
        res_ids, res_names = bs.get_residues(chain)
        seq = "".join(_three_to_one(n) for n in res_names)
        coords = get_atom_coords_residuewise(["N", "CA", "C"], chain)
        order = np.argsort(res_ids, kind="stable")
        if not np.array_equal(order, np.arange(len(res_ids))):
            res_ids = res_ids[order]
            seq = "".join(seq[i] for i in order)
            coords = coords[order]
        if len(np.unique(res_ids)) != len(res_ids):
            raise ValueError(f"{pdb_path}: chain {chain_id} has duplicate residue numbers")
        out[chain_id] = ChainStructure(
            chain_id=chain_id,
            res_ids=np.asarray(res_ids, dtype=int),
            seq=seq,
            coords=np.asarray(coords, dtype=np.float32),
        )
    return out


def _read_structure(pdb_path: str, model: int = 1):
    from biotite.structure.io import pdb as pdb_io, pdbx as pdbx_io

    lower = pdb_path.lower()
    if lower.endswith(".cif") or lower.endswith(".mmcif"):
        with open(pdb_path) as fh:
            return pdbx_io.get_structure(pdbx_io.PDBxFile.read(fh), model=model)
    if lower.endswith(".pdb") or lower.endswith(".ent"):
        with open(pdb_path) as fh:
            return pdb_io.get_structure(pdb_io.PDBFile.read(fh), model=model)
    raise ValueError(f"unrecognized structure extension: {pdb_path}")


def _three_to_one(res_name: str) -> str:
    from biotite.sequence import ProteinSequence

    try:
        return ProteinSequence.convert_letter_3to1(res_name)
    except KeyError:
        return "X"


def union_numbering(*chain_structures: ChainStructure) -> List[int]:
    """Common residue grid: the sorted union of author numbers across inputs.

    Union, not intersection: a residue resolved in only one conformation still
    belongs in the sequence, it simply has no coordinates in the other. Dropping
    it would change the token count between the two passes and break the
    comparability of the two log-likelihoods.
    """
    numbers: set = set()
    for cs in chain_structures:
        numbers.update(int(r) for r in cs.res_ids)
    return sorted(numbers)


def project_onto_grid(
    chain: ChainStructure,
    grid: Sequence[int],
) -> Tuple[str, np.ndarray]:
    """Place a chain's resolved residues onto a common numbering grid.

    Returns:
        (seq, coords) of length len(grid). Unresolved slots hold 'X' and +inf
        coordinates, matching ESM-IF1's "residue without coordinates" encoding.
    """
    index = chain.residue_map()
    n = len(grid)
    seq = []
    coords = np.full((n, 3, 3), np.inf, dtype=np.float32)
    for i, res_num in enumerate(grid):
        j = index.get(int(res_num))
        if j is None:
            seq.append("X")
        else:
            seq.append(chain.seq[j])
            coords[i] = chain.coords[j]
    return "".join(seq), coords


def check_sequence_against_grid(
    seq: str,
    chain: ChainStructure,
    grid: Sequence[int],
    label: str = "sequence",
    positions: Optional[Iterable[int]] = None,
    ignore: Iterable[int] = (),
) -> List[str]:
    """Verify a grid-indexed sequence matches what the structure resolves.

    Checks every grid slot the structure resolves, not only mutated positions:
    a numbering offset shows up as a wall of mismatches here, whereas checking
    only the mutated sites can miss it entirely.

    Args:
        seq: sequence indexed by the grid, length len(grid).
        chain: structure to check against.
        grid: author residue numbers.
        label: name used in the returned messages.
        positions: if given, only these author residue numbers are checked.
        ignore: author residue numbers to skip, for residues the structure is
            known to differ from the sequence at (e.g. engineered stabilizing
            substitutions in a prefusion-stabilized construct).

    Returns:
        A list of human-readable mismatch descriptions; empty means consistent.
        Slots the structure does not resolve are skipped, as are 'X' in seq.
    """
    if len(seq) != len(grid):
        raise ValueError(f"{label}: length {len(seq)} does not match grid length {len(grid)}")
    index = chain.residue_map()
    only = None if positions is None else {int(p) for p in positions}
    skip = {int(p) for p in ignore}
    problems: List[str] = []
    for i, res_num in enumerate(grid):
        res_num = int(res_num)
        if only is not None and res_num not in only:
            continue
        if res_num in skip:
            continue
        j = index.get(res_num)
        if j is None or seq[i] == "X":
            continue
        if seq[i] != chain.seq[j]:
            problems.append(
                f"{label}: residue {res_num} is {seq[i]!r} but chain "
                f"{chain.chain_id} resolves {chain.seq[j]!r}"
            )
    return problems


def span_numbering(*chain_structures: ChainStructure) -> List[int]:
    """Contiguous grid from the lowest to the highest author number.

    Unlike union_numbering, residues resolved in none of the inputs keep their
    slot (sequence 'X', coordinates +inf). That preserves chain-break lengths:
    collapsing a 38-residue unresolved stretch would make its two flanking
    residues look sequence-adjacent to the model, and would shift every
    downstream sequence index away from the author numbering.
    """
    lo = min(int(c.res_ids.min()) for c in chain_structures)
    hi = max(int(c.res_ids.max()) for c in chain_structures)
    return list(range(lo, hi + 1))


def resolve_chains(source, wanted: Sequence[str]) -> Dict[str, ChainStructure]:
    """Chains by id from a PDB path or from an already-built {id: ChainStructure}.

    Lets every downstream function take either a file (simple cases) or a
    pre-assembled complex (BIOMT-generated trimers, merged polypeptides).
    """
    if isinstance(source, str):
        return load_complex(source, list(wanted))
    missing = [w for w in wanted if w not in source]
    if missing:
        raise ValueError(f"chains {missing} not in assembly; have {sorted(source)}")
    return {w: source[w] for w in wanted}


def parse_biomt(pdb_path: str, biomolecule: int = 1) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Rotation/translation operators from REMARK 350 BIOMT records.

    Returns [(R (3,3), t (3,))] in file order. Only the common layout is
    supported (one "APPLY THE FOLLOWING TO CHAINS" block per biomolecule);
    anything else raises rather than applying operators to the wrong chains.
    """
    ops: Dict[int, np.ndarray] = {}
    current = None
    n_apply = 0
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("REMARK 350"):
                continue
            body = line[10:].split()
            if len(body) >= 2 and body[0] == "BIOMOLECULE:":
                current = int(body[1])
                continue
            if current != biomolecule:
                continue
            if body[:3] == ["APPLY", "THE", "FOLLOWING"]:
                n_apply += 1
                continue
            if body and body[0].startswith("BIOMT") and len(body) >= 6:
                row = int(body[0][5:]) - 1
                ops.setdefault(int(body[1]), np.zeros((3, 4)))[row] = [float(x) for x in body[2:6]]
    if n_apply > 1:
        raise NotImplementedError(
            f"{pdb_path}: {n_apply} BIOMT chain blocks for biomolecule {biomolecule}; "
            "operators would need per-chain assignment"
        )
    if not ops:
        raise ValueError(f"{pdb_path}: no REMARK 350 BIOMT operators for biomolecule {biomolecule}")
    return [(m[:, :3].copy(), m[:, 3].copy()) for _, m in sorted(ops.items())]


def merge_chains(parts: Sequence[ChainStructure], chain_id: str) -> ChainStructure:
    """Join polypeptides that form one protomer into a single chain.

    RSV F is deposited as F2 and F1 (cleaved at the furin sites) but is one
    gene product with one numbering. Author numbers must not overlap.
    """
    res = np.concatenate([p.res_ids for p in parts])
    if len(np.unique(res)) != len(res):
        raise ValueError(f"chains {[p.chain_id for p in parts]} share residue numbers; cannot merge")
    seq = "".join(p.seq for p in parts)
    coords = np.concatenate([p.coords for p in parts], axis=0)
    order = np.argsort(res, kind="stable")
    return ChainStructure(
        chain_id=chain_id,
        res_ids=res[order],
        seq="".join(seq[i] for i in order),
        coords=coords[order],
    )


def _transform(chain: ChainStructure, R: np.ndarray, t: np.ndarray, new_id: str) -> ChainStructure:
    c = chain.coords.astype(np.float64)
    ok = np.isfinite(c)
    moved = (np.where(ok, c, 0.0) @ R.T) + t
    out = np.where(ok.all(axis=-1, keepdims=True), moved, np.nan)
    return ChainStructure(new_id, chain.res_ids, chain.seq, out.astype(np.float32))


def load_protomers(
    pdb_path: str,
    groups: Dict[str, Sequence[str]],
    biomt_ops: Optional[Sequence[int]] = None,
    model: int = 1,
) -> Dict[str, ChainStructure]:
    """Build one merged chain per protomer.

    Args:
        groups: protomer name -> the file chains that make it up, e.g.
            {"P0": ["A", "B"], "P1": ["C", "D"]}.
        model: which MODEL block of the file to read (1-based). Multi-model
            files are not always NMR ensembles; check what each holds.
        biomt_ops: if given, 0-based indices into the file's BIOMT operators;
            exactly one group must then be supplied, and the result holds one
            transformed copy per operator, named "<group><k>" for k = 0, 1, ...
            in the order listed. Use this when the file stores a single
            protomer and the trimer exists only as symmetry operators.
    """
    flat = [c for ids in groups.values() for c in ids]
    chains = load_complex(pdb_path, flat, model)
    merged = {name: merge_chains([chains[c] for c in ids], name) for name, ids in groups.items()}
    if biomt_ops is None:
        return merged
    if len(merged) != 1:
        raise ValueError("biomt_ops needs exactly one protomer group")
    (name, base), = merged.items()
    ops = parse_biomt(pdb_path)
    out = {}
    for k, idx in enumerate(biomt_ops):
        if not 0 <= idx < len(ops):
            raise ValueError(f"BIOMT operator {idx} out of range; file has {len(ops)}")
        R, t = ops[idx]
        out[f"{name}{k}"] = _transform(base, R, t, f"{name}{k}")
    return out


def clip_chain(chain: ChainStructure, lo: int, hi: int) -> ChainStructure:
    """Keep residues with lo <= author number <= hi (e.g. drop an engineered
    linker or trimerization tag that is not part of the native sequence)."""
    keep = (chain.res_ids >= lo) & (chain.res_ids <= hi)
    if not keep.any():
        raise ValueError(f"chain {chain.chain_id} has no residues in {lo}-{hi}")
    idx = np.nonzero(keep)[0]
    return ChainStructure(chain.chain_id, chain.res_ids[idx],
                          "".join(chain.seq[i] for i in idx), chain.coords[idx])


def restrict_chain(chain: ChainStructure, keep: Iterable[int]) -> ChainStructure:
    """Keep only the listed author residue numbers (possibly none). Unlike
    clip_chain this takes an arbitrary set, and an empty set gives a chain with
    no coordinates, i.e. a fully masked backbone."""
    keep = {int(k) for k in keep}
    idx = [i for i, r in enumerate(chain.res_ids) if int(r) in keep]
    return ChainStructure(chain.chain_id, chain.res_ids[idx] if idx else np.array([], dtype=int),
                          "".join(chain.seq[i] for i in idx), chain.coords[idx] if idx else
                          np.zeros((0, 3, 3), dtype=np.float32))
