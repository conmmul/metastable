"""Differentiable sequence log-likelihoods under ESM-IF1, and the
conformation-differential score.

Why not call esm's helpers directly: esm.inverse_folding.util.get_sequence_loss
ends with ``.cpu().detach().numpy()``, which severs the autograd graph. That is
fine for Phase 1 scoring but useless for Phase 2 training, and having two
different code paths for scoring and training is exactly how a "the trained
model reproduces the zero-shot number" check quietly stops being true. So the
primitive here keeps the graph, and a parity test pins it to esm's own output.

Token layout, verified against esm at commit 2b36991: the inverse-folding
alphabet is ``invariant_gvp`` with ``prepend_bos=True`` and
``append_eos=False``. Tokens are ``<cath>`` followed by the L sequence tokens,
so ``prev_output_tokens = tokens[:-1]`` has length L, ``target = tokens[1:]``
has length L, and ``loss[i]`` is exactly ``-log p(seq[i])``. Positions are
therefore 0-based indices into the scored sequence, matching upstream's
``mut_type`` convention.

A deliberate departure from upstream score.py: that script's ``--sum`` branch
appends ``np.nansum(loss)``, a *positive* cross-entropy, where its averaging
branch appends a *negative* log-likelihood, so the two branches disagree in
sign. Everything here returns log-likelihoods, where higher is always better.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "StructureInputs",
    "prepare_structure",
    "encode_structure",
    "token_log_probs",
    "sequence_log_likelihood",
    "DifferentialScorer",
]


@dataclass
class StructureInputs:
    """Model-ready tensors for one backbone with a designated target chain.

    Attributes:
        coords: (L_total, 3, 3) concatenated complex coordinates, target chain
            first, chains separated by `nan` padding, `inf` at residues present
            in the sequence but lacking coordinates.
        target_len: number of residues in the target chain, i.e. the length of
            every sequence scored against this structure.
        grid: author residue numbers of the target chain, length target_len.
        name: identifier used in error messages and caches.
    """

    coords: np.ndarray
    target_len: int
    grid: List[int]
    name: str = "structure"

    def __post_init__(self) -> None:
        if self.coords.ndim != 3 or self.coords.shape[1:] != (3, 3):
            raise ValueError(f"{self.name}: coords shape {self.coords.shape}, expected (L, 3, 3)")
        if len(self.grid) != self.target_len:
            raise ValueError(
                f"{self.name}: grid has {len(self.grid)} entries but target_len is {self.target_len}"
            )
        if self.coords.shape[0] < self.target_len:
            raise ValueError(
                f"{self.name}: {self.coords.shape[0]} coordinate rows for a "
                f"target chain of {self.target_len}"
            )


def prepare_structure(
    pdb_path,
    grid: Sequence[int],
    target_chain: str,
    context_chains: Sequence[str] = (),
    name: Optional[str] = None,
) -> StructureInputs:
    """Project one chain onto `grid` and concatenate the context chains after it.

    Replicates esm.inverse_folding.multichain_util._concatenate_coords: the
    target chain goes first, and each further chain is preceded by 10 residues
    of `nan` padding. Context chains contribute coordinates only -- the decoder
    never sees their residue identities -- which is why, for a homotrimer
    carrying the same substitution in all three protomers, scoring one protomer
    in the context of the other two captures the whole sequence dependence.
    """
    from .structure import project_onto_grid, resolve_chains

    chains = resolve_chains(pdb_path, [target_chain, *context_chains])
    target_seq, target_coords = project_onto_grid(chains[target_chain], grid)

    pieces = [target_coords]
    pad = np.full((10, 3, 3), np.nan, dtype=np.float32)
    for chain_id in context_chains:
        pieces.append(pad)
        pieces.append(project_onto_grid(chains[chain_id], grid)[1])

    return StructureInputs(
        coords=np.concatenate(pieces, axis=0).astype(np.float32),
        target_len=len(grid),
        grid=[int(g) for g in grid],
        name=name or f"{pdb_path if isinstance(pdb_path, str) else 'assembly'}:{target_chain}",
    )


def _batch_converter(alphabet):
    from esm.inverse_folding.util import CoordBatchConverter

    return CoordBatchConverter(alphabet)


def encode_structure(model, alphabet, coords: np.ndarray, device) -> dict:
    """Run the GVP encoder once for a backbone.

    The encoder's inputs -- coordinates, confidence and padding mask -- do not
    depend on the sequence being scored, so this is the "encode the structure
    once" step of Algorithm 1. The result can be reused across every sequence
    scored against this backbone, which matters here because each variant costs
    two encoder passes if nothing is cached.

    Note the returned graph is live: during training the encoder is part of
    theta, so an `encoder_out` may only be reused within a single optimizer
    step (and never across a coordinate-noise resample).
    """
    converter = _batch_converter(alphabet)
    coords_t, confidence, _, _, padding_mask = converter([(coords, None, None)], device=device)
    return model.encoder(coords_t, padding_mask, confidence)


def _tokenize(alphabet, seq: str, device) -> Tensor:
    """Tokens for one sequence, matching CoordBatchConverter exactly."""
    # CoordBatchConverter mutates the alphabet this way on every call; the
    # inverse-folding checkpoints expect <cath> as the start token.
    alphabet.cls_idx = alphabet.get_idx("<cath>")
    encoded = alphabet.encode(seq)
    tokens = torch.empty(
        (1, len(encoded) + int(alphabet.prepend_bos) + int(alphabet.append_eos)),
        dtype=torch.int64,
    )
    tokens.fill_(alphabet.padding_idx)
    if alphabet.prepend_bos:
        tokens[0, 0] = alphabet.cls_idx
    tokens[0, int(alphabet.prepend_bos) : len(encoded) + int(alphabet.prepend_bos)] = torch.tensor(
        encoded, dtype=torch.int64
    )
    if alphabet.append_eos:
        tokens[0, len(encoded) + int(alphabet.prepend_bos)] = alphabet.eos_idx
    return tokens.to(device)


def token_log_probs(
    model,
    alphabet,
    seq: str,
    coords: Optional[np.ndarray] = None,
    encoder_out: Optional[dict] = None,
    device=None,
) -> Tensor:
    """Per-position log p(seq[i] | backbone, seq[:i]), shape (len(seq),).

    Supply either `coords` (the encoder runs here) or a cached `encoder_out`.
    The returned tensor is differentiable with respect to the model parameters.
    """
    if (coords is None) == (encoder_out is None):
        raise ValueError("pass exactly one of coords or encoder_out")
    if device is None:
        device = next(model.parameters()).device
    if encoder_out is None:
        encoder_out = encode_structure(model, alphabet, coords, device)

    tokens = _tokenize(alphabet, seq, device)
    prev_output_tokens = tokens[:, :-1]
    target = tokens[:, 1:]

    logits, _ = model.decoder(prev_output_tokens, encoder_out=encoder_out)
    # Decoder returns (B, C, T); cross_entropy wants exactly that against (B, T).
    loss = F.cross_entropy(logits, target, reduction="none")
    return -loss[0]


def sequence_log_likelihood(
    log_probs: Tensor,
    mask: Optional[np.ndarray] = None,
    reduction: str = "sum",
) -> Tensor:
    """Reduce per-position log-probs to one sequence log-likelihood.

    Args:
        log_probs: (L,) from token_log_probs.
        mask: optional boolean (L,) selecting which positions are summed.
            Unselected positions still act as decoder context under teacher
            forcing; they just do not enter the total.
        reduction: "sum" (Algorithm 1) or "mean" (what esm's score_sequence
            reports).
    """
    if mask is not None:
        mask_t = torch.as_tensor(np.asarray(mask, dtype=bool), device=log_probs.device)
        if mask_t.shape != log_probs.shape:
            raise ValueError(
                f"mask shape {tuple(mask_t.shape)} != log_probs shape {tuple(log_probs.shape)}"
            )
        if not bool(mask_t.any()):
            raise ValueError("mask selects no positions")
        selected = log_probs[mask_t]
    else:
        selected = log_probs

    if reduction == "sum":
        return selected.sum()
    if reduction == "mean":
        return selected.mean()
    raise ValueError(f"unknown reduction {reduction!r}")


@dataclass
class DifferentialScorer:
    """Scores sequences against a prefusion/postfusion structure pair.

    For a model M and structure X the quantity returned per structure is the
    wild-type-normalized sequence log-likelihood

        L_M(y, X) = log p_M(y | X) - log p_M(y_wt | X)

    which is the paper's best-performing multi-mutant scoring scheme. The
    conformation-differential score is the difference of those two:

        D_M(y) = L_M(y, X_pre) - L_M(y, X_post)

    The wild-type term cancels no constants here -- it is kept because it
    removes the (large) sequence-length-dependent baseline and makes scores
    comparable across variants, exactly as in the paper.

    Phase 2's DPO reward composes two of these, one for the policy and one for
    the frozen reference; see losses.differential_reward.

    Attributes:
        score_mask: boolean array over grid positions selecting which residues
            enter the sum. Defaults to every position. Restricting it to
            residues resolved in BOTH structures removes a confound: a residue
            resolved in only one conformation differs between the two passes
            partly because it has coordinates in one and not the other, which
            has nothing to do with conformational preference.
    """

    model: object
    alphabet: object
    pre: StructureInputs
    post: StructureInputs
    wt_seq: str
    score_mask: Optional[np.ndarray] = None
    reduction: str = "sum"
    device: object = None
    _cache: Dict[str, dict] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.pre.target_len != self.post.target_len:
            raise ValueError(
                f"prefusion target length {self.pre.target_len} != postfusion "
                f"{self.post.target_len}; both structures must share one residue grid"
            )
        if self.pre.grid != self.post.grid:
            raise ValueError("prefusion and postfusion grids differ; project both onto one grid")
        if len(self.wt_seq) != self.pre.target_len:
            raise ValueError(
                f"wt_seq has length {len(self.wt_seq)} but the grid has {self.pre.target_len} positions"
            )
        if self.device is None:
            self.device = next(self.model.parameters()).device

    def clear_cache(self) -> None:
        """Drop cached encoder outputs. Required after any parameter update or
        coordinate resample."""
        self._cache.clear()

    def _encoder_out(self, struct: StructureInputs, use_cache: bool) -> dict:
        if not use_cache:
            return encode_structure(self.model, self.alphabet, struct.coords, self.device)
        if struct.name not in self._cache:
            self._cache[struct.name] = encode_structure(
                self.model, self.alphabet, struct.coords, self.device
            )
        return self._cache[struct.name]

    def log_likelihood(self, seq: str, struct: StructureInputs, use_cache: bool = True) -> Tensor:
        """Raw (un-normalized) sequence log-likelihood against one structure."""
        if len(seq) != struct.target_len:
            raise ValueError(
                f"sequence length {len(seq)} != target chain length {struct.target_len} "
                f"for {struct.name}"
            )
        lp = token_log_probs(
            self.model,
            self.alphabet,
            seq,
            encoder_out=self._encoder_out(struct, use_cache),
            device=self.device,
        )
        return sequence_log_likelihood(lp, mask=self.score_mask, reduction=self.reduction)

    def normalized(self, seq: str, struct: StructureInputs, use_cache: bool = True) -> Tensor:
        """Wild-type-normalized log-likelihood L_M(y, X)."""
        return self.log_likelihood(seq, struct, use_cache) - self.log_likelihood(
            self.wt_seq, struct, use_cache
        )

    def differential(self, seq: str, use_cache: bool = True) -> Tensor:
        """Conformation-differential score D_M(y)."""
        return self.normalized(seq, self.pre, use_cache) - self.normalized(
            seq, self.post, use_cache
        )

    def score_all(self, seq: str, use_cache: bool = True) -> Dict[str, Tensor]:
        """Every quantity Phase 1 reports, in one pass over the two structures."""
        pre_n = self.normalized(seq, self.pre, use_cache)
        post_n = self.normalized(seq, self.post, use_cache)
        return {
            "pre": pre_n,
            "post": post_n,
            "differential": pre_n - post_n,
        }
