"""Shared fixtures: synthetic PDB files with controlled numbering gaps.

The ATOM record is column-addressed, and biotite parses it by fixed columns.
Getting a field one column off does not raise -- it silently yields empty chain
ids and unparseable residue names -- so the layout below is spelled out and
`test_fixture_pdb_round_trips` asserts a written file reads back intact.

    cols 1-6   "ATOM  "        cols 31-38  x
    cols 7-11  serial          cols 39-46  y
    col  12    space           cols 47-54  z
    cols 13-16 atom name       cols 55-60  occupancy
    col  17    altLoc          cols 61-66  tempFactor
    cols 18-20 resName         cols 67-76  spaces
    col  21    space           cols 77-78  element
    col  22    chainID
    cols 23-26 resSeq
    col  27    iCode
    cols 28-30 spaces
"""

import math

import numpy as np
import pytest

_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}

BACKBONE = (("N", "N"), ("CA", "C"), ("C", "C"))


def atom_record(serial, atom, res_name, chain_id, res_seq, xyz, element, ins_code=" "):
    """One ATOM record, 78 columns, fields in their specified positions."""
    # Atom names shorter than four characters start at column 14, not 13.
    name = atom if len(atom) >= 4 else " " + atom
    rec = (
        f"ATOM  {serial:>5d} {name:<4s} {res_name:>3s} {chain_id:1s}"
        f"{res_seq:>4d}{ins_code:1s}   "
        f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
        f"{1.00:>6.2f}{0.00:>6.2f}          {element:>2s}"
    )
    assert len(rec) == 78, f"ATOM record is {len(rec)} columns, expected 78"
    return rec


def write_pdb(path, chains, ins_code_at=None):
    """Write a backbone-only PDB.

    Args:
        path: destination path.
        chains: mapping chain_id -> list of (res_number, one_letter_aa) or
            (res_number, one_letter_aa, (3,3) backbone coordinate array).
        ins_code_at: optional (chain_id, res_number) given a non-blank
            insertion code, to exercise the loader's guard.
    """
    serial = 1
    lines = []
    for chain_id, residues in chains.items():
        for entry in residues:
            if len(entry) == 3:
                res_num, aa, coords = entry
            else:
                res_num, aa = entry
                coords = np.array(
                    [[res_num + 0.1 * k, float(ord(chain_id) - 64), 0.5 * k] for k in range(3)]
                )
            ins = " "
            if ins_code_at is not None and (chain_id, res_num) == tuple(ins_code_at):
                ins = "A"
            for (atom, element), xyz in zip(BACKBONE, coords):
                lines.append(
                    atom_record(serial, atom, _THREE[aa], chain_id, res_num, xyz, element, ins)
                )
                serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def ideal_helix(n_res, start_res=1, y_offset=0.0, turn_deg=100.0):
    """Backbone atoms on an ideal alpha helix.

    The GVP encoder builds local rotation frames from N, CA and C, so a
    degenerate backbone (collinear atoms, zero-length bonds) can yield
    non-finite features. Real helical geometry keeps the model tests honest
    about numerics rather than exercising a pathological input.
    """
    residues = []
    radius, rise, turn = 2.3, 1.5, math.radians(turn_deg)
    for i in range(n_res):
        theta = i * turn
        ca = np.array(
            [radius * math.cos(theta), radius * math.sin(theta) + y_offset, i * rise]
        )
        n = ca + np.array([0.45, -0.75, -1.0])
        c = ca + np.array([-0.45, 0.75, 1.0])
        residues.append((start_res + i, np.stack([n, ca, c])))
    return residues


@pytest.fixture
def prefusion_pdb(tmp_path):
    """Chain A residues 1-10, with 5 and 6 unresolved; chain B is a copy."""
    seq = {1: "M", 2: "K", 3: "V", 4: "L", 7: "A", 8: "G", 9: "W", 10: "Y"}
    residues = [(n, aa) for n, aa in sorted(seq.items())]
    return write_pdb(tmp_path / "pre.pdb", {"A": residues, "B": residues})


@pytest.fixture
def postfusion_pdb(tmp_path):
    """Same construct, but residues 5 and 6 are resolved and 9, 10 are not."""
    seq = {1: "M", 2: "K", 3: "V", 4: "L", 5: "D", 6: "T", 7: "A", 8: "G"}
    residues = [(n, aa) for n, aa in sorted(seq.items())]
    return write_pdb(tmp_path / "post.pdb", {"A": residues, "B": residues})


@pytest.fixture
def offset_pdb(tmp_path):
    """Chain A numbered 101-110 instead of 1-10, to catch numbering offsets."""
    seq = "MKVLDTAGWY"
    residues = [(100 + i + 1, aa) for i, aa in enumerate(seq)]
    return write_pdb(tmp_path / "offset.pdb", {"A": residues})


@pytest.fixture
def inscode_pdb(tmp_path):
    return write_pdb(
        tmp_path / "ins.pdb", {"A": [(1, "M"), (2, "K"), (3, "V")]}, ins_code_at=("A", 2)
    )


HELIX_SEQ = "MKVLDTAGWYQFSNEIRHPCMKVL"
HELIX_OMITTED = (9, 10)


@pytest.fixture
def helix_pdb(tmp_path):
    """A 24-residue helical chain A plus a displaced copy as chain B.

    Residues 9 and 10 are omitted so the fixture also carries a numbering gap.
    Returns (path, full_sequence, omitted_residue_numbers).
    """
    chains = {}
    for chain_id, offset in (("A", 0.0), ("B", 14.0)):
        chains[chain_id] = [
            (res_num, aa, coords)
            for (res_num, coords), aa in zip(ideal_helix(24, 1, offset), HELIX_SEQ)
            if res_num not in HELIX_OMITTED
        ]
    return write_pdb(tmp_path / "helix.pdb", chains), HELIX_SEQ, set(HELIX_OMITTED)


def _helix_file(path, turn_deg, omitted):
    chains = {}
    for chain_id, offset in (("A", 0.0), ("B", 14.0)):
        chains[chain_id] = [
            (res_num, aa, coords)
            for (res_num, coords), aa in zip(ideal_helix(24, 1, offset, turn_deg), HELIX_SEQ)
            if res_num not in omitted
        ]
    return write_pdb(path, chains)


@pytest.fixture
def helix_pair_pdbs(tmp_path):
    """Two different backbones of one 24-residue construct (a 'pre' and a 'post').

    The geometries differ (100 vs 92 degrees per residue) and each omits a
    different pair of residues, so the grid is a true union and the
    resolved-in-both mask is a strict subset of it.
    """
    pre = _helix_file(tmp_path / "pre_h.pdb", 100.0, {9, 10})
    post = _helix_file(tmp_path / "post_h.pdb", 92.0, {20, 21})
    return pre, post
