"""Interface diagnostic: does the model use the neighbouring protomers?

Two questions, answered per variant stratum:

1. Context effect. How much does scoring with the other protomers present
   change the differential score, compared with scoring one protomer alone?
   If trimer context were ignored, the change would be ~0 everywhere; if the
   model uses it, the change should be larger for variants at the interface.
2. Performance. Does the (context) differential correlate with the labels
   better or worse at interface positions than elsewhere?

"Interface" is a backbone-only proxy: a residue is interfacial in a structure
if its CA lies within `cutoff` Angstrom of any CA in another protomer. The
loader keeps only N/CA/C, so side-chain contacts are not seen; the cutoff
default (10 A) is deliberately generous to allow for side-chain reach, and is
a parameter because the right value is a judgment call. Strata:

    interface_differs  a mutated residue is interfacial in exactly one of
                       the two conformations. This is the only case the
                       differential score can in principle detect, because
                       an effect that is the same in both cancels.
    interface_shared   interfacial in both (and none of the above)
    non_interface      no mutated residue is interfacial in either

A variant takes the first stratum in that order that applies to any of its
mutated positions. Wild-type rows have no mutated position and are excluded.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "STRATA", "interface_flags", "position_classes", "variant_stratum",
    "cluster_bootstrap_spearman", "score_with_context", "context_ablation",
    "stratified_report", "context_effect_by_stratum",
]

STRATA = ("interface_differs", "interface_shared", "non_interface")


def interface_flags(
    pdb_path: str,
    grid: Sequence[int],
    target_chains: Sequence[str],
    all_chains: Sequence[str],
    cutoff: float = 10.0,
) -> np.ndarray:
    """Boolean per grid slot: CA within `cutoff` A of a CA in another chain.

    A slot is flagged if it is interfacial in ANY of `target_chains`. Slots the
    structure does not resolve are False (unknown is not evidence of contact).
    """
    from .structure import resolve_chains

    chains = resolve_chains(pdb_path, list(all_chains))
    flags = np.zeros(len(grid), dtype=bool)
    for t in target_chains:
        own = chains[t]
        others = [chains[c].coords[:, 1, :] for c in all_chains if c != t]
        if not others:
            continue
        other_ca = np.concatenate(others, axis=0)
        other_ca = other_ca[np.isfinite(other_ca).all(axis=1)]
        if len(other_ca) == 0:
            continue
        index = own.residue_map()
        for i, r in enumerate(grid):
            j = index.get(int(r))
            if j is None:
                continue
            ca = own.coords[j, 1, :]
            if not np.isfinite(ca).all():
                continue
            if np.sqrt(((other_ca - ca) ** 2).sum(axis=1)).min() <= cutoff:
                flags[i] = True
    return flags


def position_classes(
    flags_pre: np.ndarray, flags_post: np.ndarray, grid: Sequence[int]
) -> Dict[int, str]:
    """author residue number -> 'shared' | 'pre_only' | 'post_only' | 'none'."""
    out = {}
    for r, a, b in zip(grid, flags_pre, flags_post):
        out[int(r)] = "shared" if a and b else "pre_only" if a else "post_only" if b else "none"
    return out


def variant_stratum(positions: Sequence[int], pos_class: Dict[int, str]) -> str:
    classes = [pos_class[int(p)] for p in positions]
    if any(c in ("pre_only", "post_only") for c in classes):
        return "interface_differs"
    if any(c == "shared" for c in classes):
        return "interface_shared"
    return "non_interface"


def cluster_bootstrap_spearman(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0
) -> Tuple[float, float, float]:
    """Spearman rho with a percentile CI from resampling whole groups.

    Variants at one position are not independent draws, so resampling variants
    would give intervals that are too narrow. Groups are resampled with
    replacement; fewer than 5 groups returns a NaN interval.
    """
    from scipy.stats import spearmanr

    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)

    def rho(a, b):
        if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
            return float("nan")
        return float(spearmanr(a, b).statistic)

    point = rho(x, y)
    ids = np.unique(groups)
    if len(ids) < 5:
        return point, float("nan"), float("nan")
    members = {g: np.nonzero(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        r = rho(x[idx], y[idx])
        if not np.isnan(r):
            draws.append(r)
    if len(draws) < 0.5 * n_boot:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def score_with_context(
    model,
    alphabet,
    pre_path: str,
    post_path: str,
    grid: Sequence[int],
    wt_seq: str,
    seqs: Sequence[str],
    target_chains: Sequence[str],
    all_chains: Sequence[str],
    use_context: bool,
    mask: Optional[np.ndarray] = None,
    known_differences: Sequence[int] = (),
) -> pd.DataFrame:
    """WT-normalized pre, post and differential scores, averaged over chains.

    Each target chain is scored in turn, with the remaining protomers as
    context (use_context=True) or alone (False), and the scores averaged,
    which is how the paper treats identical chains of a multimer.
    """
    import torch

    from .scoring import DifferentialScorer, prepare_structure
    from .structure import check_sequence_against_grid, resolve_chains

    # Every target chain must carry the same wild-type sequence as the grid,
    # otherwise one string cannot index all of them.
    for path in (pre_path, post_path):
        chains = resolve_chains(path, list(all_chains))
        for t in target_chains:
            bad = check_sequence_against_grid(
                wt_seq, chains[t], grid, label=f"{path if isinstance(path, str) else 'assembly'}:{t}",
                ignore=known_differences)
            if bad:
                raise ValueError(f"chain {t} disagrees with the wild-type sequence: {bad[0]}")

    per_chain = []
    for t in target_chains:
        ctx = [c for c in all_chains if c != t] if use_context else []
        pre = prepare_structure(pre_path, grid, t, ctx, name=f"pre:{t}")
        post = prepare_structure(post_path, grid, t, ctx, name=f"post:{t}")
        sc = DifferentialScorer(model=model, alphabet=alphabet, pre=pre, post=post,
                                wt_seq=wt_seq, score_mask=mask)
        with torch.no_grad():
            wt_pre = float(sc.log_likelihood(wt_seq, pre))
            wt_post = float(sc.log_likelihood(wt_seq, post))
            rows = [(float(sc.log_likelihood(s, pre)) - wt_pre,
                     float(sc.log_likelihood(s, post)) - wt_post) for s in seqs]
        a = np.array(rows)
        per_chain.append(a)
    m = np.mean(per_chain, axis=0)
    return pd.DataFrame({"pre": m[:, 0], "post": m[:, 1], "differential": m[:, 0] - m[:, 1]})


def context_ablation(
    model, alphabet, pre_path, post_path, grid, wt_seq, seqs, target_chains, all_chains, mask=None,
    known_differences=(),
) -> pd.DataFrame:
    """Scores with and without trimer context, and their difference."""
    kw = dict(model=model, alphabet=alphabet, pre_path=pre_path, post_path=post_path, grid=grid,
              wt_seq=wt_seq, seqs=seqs, target_chains=target_chains, all_chains=all_chains, mask=mask,
              known_differences=known_differences)
    with_c = score_with_context(use_context=True, **kw)
    without = score_with_context(use_context=False, **kw)
    out = pd.concat([with_c.add_suffix("_ctx"), without.add_suffix("_alone")], axis=1)
    out["delta_differential"] = out["differential_ctx"] - out["differential_alone"]
    return out


def stratified_report(
    df: pd.DataFrame, score_cols: Sequence[str], label_col: str = "label",
    stratum_col: str = "stratum", group_col: str = "group", n_boot: int = 1000, seed: int = 0,
) -> pd.DataFrame:
    """Spearman (with position-cluster CI) of each score vs label, per stratum
    and overall."""
    rows = []
    for name, sub in [("all", df)] + [(s, df[df[stratum_col] == s]) for s in STRATA]:
        for col in score_cols:
            rho, lo, hi = cluster_bootstrap_spearman(
                sub[col].to_numpy(), sub[label_col].to_numpy(), sub[group_col].to_numpy(),
                n_boot=n_boot, seed=seed)
            rows.append({"stratum": name, "score": col, "n": len(sub),
                         "n_positions": int(sub[group_col].nunique()),
                         "spearman": rho, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def context_effect_by_stratum(df: pd.DataFrame, stratum_col: str = "stratum") -> pd.DataFrame:
    """How much trimer context moves the differential, per stratum."""
    d = df.assign(abs_delta=df["delta_differential"].abs())
    out = d.groupby(stratum_col)["abs_delta"].agg(["count", "mean", "median"]).reindex(STRATA)
    out["x_vs_non_interface"] = out["mean"] / out.loc["non_interface", "mean"]
    return out.reset_index()
