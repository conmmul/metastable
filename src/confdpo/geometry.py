"""Per-position geometry from the two trimers (frozen features; no model involved)."""
from typing import Dict, Sequence

import numpy as np

from .structure import ChainStructure, project_onto_grid

__all__ = ["slot_ca", "burial", "interface", "displacement", "geometry_table"]


def slot_ca(chains: Dict[str, ChainStructure], grid: Sequence[int]) -> Dict[str, np.ndarray]:
    """CA coordinates per protomer on the grid; nan where unresolved."""
    out = {}
    for k, c in chains.items():
        ca = project_onto_grid(c, grid)[1][:, 1, :].astype(float)
        ca[~np.isfinite(ca).all(axis=1)] = np.nan
        out[k] = ca
    return out


def burial(ca: Dict[str, np.ndarray], target: str, cutoff: float = 10.0) -> np.ndarray:
    """CA neighbours within `cutoff` A (all protomers, self excluded) per slot of `target`."""
    allca = np.concatenate([v[np.isfinite(v).all(axis=1)] for v in ca.values()])
    t = ca[target]
    d = np.sqrt(((t[:, None, :] - allca[None, :, :]) ** 2).sum(-1))
    n = (d <= cutoff).sum(1) - 1                      # remove the residue itself
    return np.where(np.isfinite(t).all(axis=1), n, np.nan).astype(float)


def interface(ca: Dict[str, np.ndarray], target: str, cutoff: float = 10.0) -> np.ndarray:
    """Number of CA within `cutoff` A in the OTHER protomers per slot of `target`."""
    other = [v[np.isfinite(v).all(axis=1)] for k, v in ca.items() if k != target]
    other = np.concatenate(other)
    t = ca[target]
    d = np.sqrt(((t[:, None, :] - other[None, :, :]) ** 2).sum(-1))
    return np.where(np.isfinite(t).all(axis=1), (d <= cutoff).sum(1), np.nan).astype(float)


def displacement(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-slot CA distance after the best rigid superposition of b onto a (Kabsch,
    over slots resolved in both). nan where either is unresolved."""
    ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    A, B = a[ok], b[ok]
    ca_, cb_ = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - cb_).T @ (A - ca_))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    moved = (b - cb_) @ R + ca_
    return np.where(ok, np.sqrt(((moved - a) ** 2).sum(1)), np.nan)


def geometry_table(pre: Dict[str, ChainStructure], post: Dict[str, ChainStructure], grid: Sequence[int]):
    """DataFrame indexed by grid position: burial/interface in each state, their change,
    and the pre->post CA displacement, each averaged over protomers."""
    import pandas as pd

    cp, cq = slot_ca(pre, grid), slot_ca(post, grid)
    ks = sorted(cp)
    avg = lambda f: np.nanmean(np.stack([f(k) for k in ks]), axis=0)
    t = pd.DataFrame({"position": np.asarray(grid, int)})
    t["burial_pre"] = avg(lambda k: burial(cp, k)); t["burial_post"] = avg(lambda k: burial(cq, k))
    t["iface_pre"] = avg(lambda k: interface(cp, k)); t["iface_post"] = avg(lambda k: interface(cq, k))
    t["d_burial"] = t.burial_pre - t.burial_post
    t["d_iface"] = t.iface_pre - t.iface_post
    t["displacement"] = avg(lambda k: displacement(cp[k], cq[k]))
    return t
