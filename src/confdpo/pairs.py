"""Construction of preference examples from a labelled variant frame.

An Example is a small set of K sequences with their labels, ordered so the
paired loss can treat index 0 as the winner. Pairs are only ever drawn from the
frame passed in, so building them from a training split cannot leak validation
variants.

`min_gap` is in label units (the label is log(ratio_variant / ratio_WT)). A
pair whose labels differ by less than the experimental noise teaches the model
to rank noise; the gap threshold is the guard the brief asks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

__all__ = ["Example", "build_pair_examples", "build_group_examples", "eligible_pair_count"]


@dataclass(frozen=True)
class Example:
    seqs: tuple
    labels: tuple  # same order as seqs; for pairs, index 0 is the winner


def _labels(frame: pd.DataFrame) -> np.ndarray:
    for col in ("seq", "label"):
        if col not in frame.columns:
            raise ValueError(f"frame needs a {col!r} column; has {list(frame.columns)}")
    return frame["label"].to_numpy(dtype=float)


def eligible_pair_count(frame: pd.DataFrame, min_gap: float) -> int:
    y = _labels(frame)
    return int((y[:, None] - y[None, :] >= min_gap).sum())


def build_pair_examples(
    frame: pd.DataFrame, n: int, min_gap: float, rng: np.random.Generator
) -> List[Example]:
    """Sample `n` (winner, loser) pairs with label gap >= min_gap.

    Sampling is with replacement only when fewer than `n` pairs are eligible.
    Pairs of identical sequences cannot occur (their gap is 0), so min_gap must
    be > 0 for the gap filter to exclude duplicates; this is enforced.
    """
    if min_gap <= 0:
        raise ValueError("min_gap must be > 0 so that a variant is never paired with itself")
    y = _labels(frame)
    seqs = frame["seq"].tolist()
    w, l = np.nonzero(y[:, None] - y[None, :] >= min_gap)
    if len(w) == 0:
        raise ValueError(
            f"no pairs with label gap >= {min_gap}; label range is [{y.min():.3f}, {y.max():.3f}]"
        )
    pick = rng.choice(len(w), size=n, replace=len(w) < n)
    return [Example((seqs[w[i]], seqs[l[i]]), (y[w[i]], y[l[i]])) for i in pick]


def build_group_examples(
    frame: pd.DataFrame,
    n: int,
    k: int,
    min_gap: float,
    rng: np.random.Generator,
    max_tries: int = 50,
) -> List[Example]:
    """Sample `n` groups of `k` distinct variants whose label range >= min_gap.

    Groups whose labels are all within min_gap carry no usable ordering signal
    (the target softmax is near uniform), so they are redrawn.
    """
    y = _labels(frame)
    seqs = frame["seq"].tolist()
    if len(frame) < k:
        raise ValueError(f"need at least {k} variants, have {len(frame)}")
    out: List[Example] = []
    for _ in range(n):
        for _try in range(max_tries):
            idx = rng.choice(len(frame), size=k, replace=False)
            if y[idx].max() - y[idx].min() >= min_gap:
                break
        else:
            raise ValueError(
                f"could not draw a group of {k} with label range >= {min_gap} "
                f"in {max_tries} tries; lower min_gap or group_size"
            )
        out.append(Example(tuple(seqs[i] for i in idx), tuple(float(y[i]) for i in idx)))
    return out
