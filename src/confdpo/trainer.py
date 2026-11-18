"""Conformation-differential DPO trainer.

Reward for a sequence y (see losses.differential_reward):

    r(y) = beta * [ (log p_th(y|X_pre) - log p_ref(y|X_pre))
                  - (log p_th(y|X_post) - log p_ref(y|X_post)) ]

Design decisions that are easy to get wrong, and why they are what they are:

* The policy always runs in eval mode. Dropout in the policy but not the
  reference would make theta != ref at initialization, so rewards would start
  nonzero and the "loss = log 2 at init" invariant would fail.
* Coordinate noise is applied to policy AND reference. Reference values cached
  from clean coordinates are only valid when no noise is used; with noise on,
  the reference is evaluated online on the same noisy coordinates, otherwise
  rewards would again be nonzero at init.
* With the encoder frozen (the default; see scripts/probe_memory.py, full
  backprop through the GVP encoder does not fit for large trimers), the
  structure is encoded once per step with no graph, and each example's loss is
  backpropagated separately so only one decoder graph is alive at a time.
* log-likelihoods are summed over positions in `mask`. By default that is the
  set of residues resolved in BOTH structures, so the score does not pick up a
  difference that comes only from one structure lacking coordinates at a site.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from .losses import differential_reward, paired_dpo_loss, weighted_dpo_loss
from .evaluation import assert_position_disjoint
from .pairs import Example, build_group_examples, build_pair_examples
from .scoring import (
    StructureInputs,
    encode_structure,
    sequence_log_likelihood,
    token_log_probs,
)

__all__ = ["TrainConfig", "ConformationDPOTrainer", "load_model", "apply_scope", "load_trainable"]


@dataclass
class TrainConfig:
    mode: str = "paired"  # "paired" or "weighted"
    reward_mode: str = "differential"  # "differential" (pre - post) or "pre_only" (prefusion structure alone)
    init: str = "proteindpo"  # "vanilla" or "proteindpo"; the init is also the reference
    vanilla_weights: str = "weights/esm_if1_gvp4_t16_142M_UR50.pt"
    dpo_weights: str = "weights/paired_weights.pt"
    lr: float = 1e-7
    beta: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    noise_sigma: float = 0.1  # Angstrom, Gaussian, on finite coordinates
    batch_size: int = 32
    group_size: int = 2  # K for weighted mode; paired mode is always 2
    min_gap: float = 0.5  # minimum label gap for a pair/group, in label units
    label_temperature: float = 0.1
    reward_temperature: float = 1.0
    epochs: int = 30
    patience: int = 5
    examples_per_epoch: Optional[int] = None  # default: number of training variants
    train_scope: str = "decoder"  # "decoder", "decoder_last:N", or "all"
    mask_mode: str = "both"  # "both" = residues resolved in both structures; "all"
    seed: int = 0
    out_dir: str = "results/run"
    device: str = "cuda:0"

    def __post_init__(self):
        self.betas = tuple(self.betas)
        if self.mode not in ("paired", "weighted"):
            raise ValueError(f"mode must be 'paired' or 'weighted', got {self.mode!r}")
        if self.mode == "paired":
            self.group_size = 2
        if self.reward_mode not in ("differential", "pre_only"):
            raise ValueError(f"reward_mode must be 'differential' or 'pre_only', got {self.reward_mode!r}")
        if self.init not in ("vanilla", "proteindpo"):
            raise ValueError(f"init must be 'vanilla' or 'proteindpo', got {self.init!r}")
        if self.mask_mode not in ("both", "all"):
            raise ValueError(f"mask_mode must be 'both' or 'all', got {self.mask_mode!r}")

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "TrainConfig":
        import yaml

        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        data.update(overrides)
        return cls(**data)


def load_model(cfg: TrainConfig, device=None):
    """Load vanilla ESM-IF1, then overlay the ProteinDPO weights if requested."""
    import esm

    model, alphabet = esm.pretrained.load_model_and_alphabet_local(cfg.vanilla_weights)
    if cfg.init == "proteindpo":
        sd = torch.load(cfg.dpo_weights, map_location="cpu")
        model.load_state_dict(sd, strict=True)
    return model.to(device or cfg.device), alphabet


def apply_scope(model, scope: str) -> List[Tuple[str, torch.nn.Parameter]]:
    """Freeze everything, then unfreeze the parameters named by `scope`."""
    for p in model.parameters():
        p.requires_grad_(False)
    if scope == "all":
        chosen = model
        params = list(model.named_parameters())
    elif scope == "decoder":
        params = [(f"decoder.{n}", p) for n, p in model.decoder.named_parameters()]
    elif scope.startswith("decoder_last:"):
        n = int(scope.split(":", 1)[1])
        total = len(model.decoder.layers)
        if not 1 <= n <= total:
            raise ValueError(f"decoder_last:{n} out of range, decoder has {total} layers")
        params = []
        for i in range(total - n, total):
            params += [
                (f"decoder.layers.{i}.{k}", p) for k, p in model.decoder.layers[i].named_parameters()
            ]
    else:
        raise ValueError(f"unknown train_scope {scope!r}")
    for _, p in params:
        p.requires_grad_(True)
    return params


def load_trainable(model, path: str) -> dict:
    """Load a checkpoint written by the trainer (trainable tensors only)."""
    ck = torch.load(path, map_location="cpu")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, t in ck["trainable"].items():
            params[name].copy_(t)
    return ck


@dataclass
class _Ctx:
    coords: Dict[str, np.ndarray]
    enc: Dict[str, Optional[dict]]  # policy encoder outputs; None => recompute with grad
    ref_enc: Optional[Dict[str, dict]]  # None => use the precomputed clean cache


def perturb(coords: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise to finite coordinates; nan (padding) and inf (no
    coordinates) entries are left exactly as they are."""
    if sigma <= 0:
        return coords
    noise = rng.normal(0.0, sigma, size=coords.shape).astype(coords.dtype)
    return np.where(np.isfinite(coords), coords + noise, coords)


class ConformationDPOTrainer:
    def __init__(
        self,
        cfg: TrainConfig,
        model,
        alphabet,
        pre: StructureInputs,
        post: StructureInputs,
        score_mask: Optional[np.ndarray] = None,
    ):
        if pre.grid != post.grid:
            raise ValueError("pre and post structures must share one residue grid")
        self.cfg, self.alphabet, self.pre, self.post = cfg, alphabet, pre, post
        # pre_only never touches the postfusion structure: half the passes, and
        # the reward cannot depend on it.
        self.keys = ("pre", "post") if cfg.reward_mode == "differential" else ("pre",)
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.mask = score_mask if cfg.mask_mode == "both" else None
        if cfg.mask_mode == "both" and score_mask is None:
            raise ValueError("mask_mode='both' needs score_mask (residues resolved in both)")

        self.ref = copy.deepcopy(model).eval()
        for p in self.ref.parameters():
            p.requires_grad_(False)

        self.params = apply_scope(self.model, cfg.train_scope)
        self.encoder_trainable = any(p.requires_grad for p in self.model.encoder.parameters())
        self.opt = torch.optim.AdamW(
            [p for _, p in self.params],
            lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay,
        )
        self.ref_cache: Dict[str, Tuple[float, float]] = {}

    # ------------------------------------------------------------------ scoring
    def _struct(self):
        full = {"pre": self.pre, "post": self.post}
        return {k: full[k] for k in self.keys}

    def _ll(self, model, seq, enc) -> torch.Tensor:
        lp = token_log_probs(model, self.alphabet, seq, encoder_out=enc, device=self.device)
        return sequence_log_likelihood(lp, mask=self.mask, reduction="sum")

    @torch.no_grad()
    def precompute_reference(self, seqs) -> None:
        """Reference log-likelihoods on clean coordinates, cached by sequence."""
        enc = {k: encode_structure(self.ref, self.alphabet, s.coords, self.device)
               for k, s in self._struct().items()}
        for seq in dict.fromkeys(seqs):
            if seq not in self.ref_cache:
                self.ref_cache[seq] = tuple(
                    float(self._ll(self.ref, seq, enc[k])) for k in self.keys
                )

    def make_context(self, train: bool, rng: Optional[np.random.Generator] = None) -> _Ctx:
        noisy = train and self.cfg.noise_sigma > 0
        coords = {
            k: perturb(s.coords, self.cfg.noise_sigma, rng) if noisy else s.coords
            for k, s in self._struct().items()
        }
        with torch.no_grad():
            enc = {
                k: (None if self.encoder_trainable
                    else encode_structure(self.model, self.alphabet, c, self.device))
                for k, c in coords.items()
            }
            ref_enc = ({k: encode_structure(self.ref, self.alphabet, c, self.device)
                        for k, c in coords.items()} if noisy else None)
        return _Ctx(coords, enc, ref_enc)

    def _policy_ll(self, seq, ctx: _Ctx):
        out = []
        for k in self.keys:
            enc = ctx.enc[k]
            if enc is None:  # trainable encoder: fresh graph per example
                enc = encode_structure(self.model, self.alphabet, ctx.coords[k], self.device)
            out.append(self._ll(self.model, seq, enc))
        return out

    def _ref_ll(self, seq, ctx: _Ctx):
        if ctx.ref_enc is not None:
            with torch.no_grad():
                return [self._ll(self.ref, seq, ctx.ref_enc[k]) for k in self.keys]
        if seq not in self.ref_cache:
            raise KeyError("reference not precomputed for a sequence; call precompute_reference")
        return [torch.tensor(v, device=self.device) for v in self.ref_cache[seq]]

    def rewards(self, seqs, ctx: _Ctx) -> torch.Tensor:
        pol = [self._policy_ll(s, ctx) for s in seqs]
        ref = [self._ref_ll(s, ctx) for s in seqs]
        t = lambda xs, j: torch.stack([x[j] for x in xs])
        if self.cfg.reward_mode == "pre_only":
            zero = torch.zeros(len(seqs), device=self.device)
            return differential_reward(t(pol, 0), zero, t(ref, 0), zero, self.cfg.beta)
        return differential_reward(t(pol, 0), t(pol, 1), t(ref, 0), t(ref, 1), self.cfg.beta)

    def example_loss(self, ex: Example, ctx: _Ctx) -> Tuple[torch.Tensor, torch.Tensor]:
        r = self.rewards(ex.seqs, ctx)
        if self.cfg.mode == "paired":
            loss = paired_dpo_loss(r[0:1], r[1:2])
        else:
            labels = torch.tensor(ex.labels, dtype=r.dtype, device=r.device)[None]
            loss = weighted_dpo_loss(
                r[None], labels, self.cfg.label_temperature, self.cfg.reward_temperature
            )
        return loss, r.detach()

    # ----------------------------------------------------------------- stepping
    def train_step(self, examples: List[Example], rng: np.random.Generator) -> dict:
        ctx = self.make_context(True, rng)
        self.opt.zero_grad(set_to_none=True)
        losses, acc, margin = [], [], []
        for ex in examples:
            loss, r = self.example_loss(ex, ctx)
            (loss / len(examples)).backward()
            losses.append(float(loss))
            order = np.argsort(-np.array(ex.labels))
            acc.append(float(r[order[0]] > r[order[-1]]))
            margin.append(float(r[order[0]] - r[order[-1]]))
        gnorm = torch.nn.utils.clip_grad_norm_(
            [p for _, p in self.params], self.cfg.grad_clip
        )
        self.opt.step()
        return {"loss": float(np.mean(losses)), "reward_acc": float(np.mean(acc)),
                "margin": float(np.mean(margin)), "grad_norm": float(gnorm)}

    @torch.no_grad()
    def evaluate(self, frame: pd.DataFrame, examples: List[Example]) -> dict:
        from scipy.stats import spearmanr

        ctx = self.make_context(False)
        losses, acc = [], []
        for ex in examples:
            loss, r = self.example_loss(ex, ctx)
            losses.append(float(loss))
            order = np.argsort(-np.array(ex.labels))
            acc.append(float(r[order[0]] > r[order[-1]]))
        uniq = frame.drop_duplicates("seq")
        r_all = self.rewards(uniq["seq"].tolist(), ctx).cpu().numpy()
        rho = spearmanr(r_all, uniq["label"].to_numpy()).statistic if len(uniq) > 2 else float("nan")
        return {"val_loss": float(np.mean(losses)), "val_acc": float(np.mean(acc)),
                "val_spearman": float(rho)}

    # ---------------------------------------------------------------------- fit
    def _examples(self, frame, n, rng):
        if self.cfg.mode == "paired":
            return build_pair_examples(frame, n, self.cfg.min_gap, rng)
        return build_group_examples(frame, n, self.cfg.group_size, self.cfg.min_gap, rng)

    def save_checkpoint(self, path: str, **meta) -> None:
        trainable = {n: p.detach().cpu() for n, p in self.params}
        torch.save({"trainable": trainable, "config": asdict(self.cfg), **meta}, path)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> List[dict]:
        cfg = self.cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        leak = set(train["seq"]) & set(val["seq"])
        if leak:
            raise ValueError(f"{len(leak)} sequences appear in both train and validation")
        assert_position_disjoint(train, val)

        with open(os.path.join(cfg.out_dir, "config.json"), "w") as fh:
            json.dump({**asdict(cfg), "env": _env_info()}, fh, indent=2)

        self.precompute_reference(list(train["seq"]) + list(val["seq"]))
        val_ex = self._examples(val, len(val), np.random.default_rng(cfg.seed + 1))
        n_epoch = cfg.examples_per_epoch or len(train)

        history, best, bad = [], float("inf"), 0
        log = open(os.path.join(cfg.out_dir, "metrics.jsonl"), "a")

        def record(row):
            history.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()

        record({"epoch": 0, "train_loss": float("nan"), **self.evaluate(val, val_ex)})
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.time()
            exs = self._examples(train, n_epoch, rng)
            steps = [self.train_step(exs[i:i + cfg.batch_size], rng)
                     for i in range(0, len(exs), cfg.batch_size)]
            row = {"epoch": epoch, "train_loss": float(np.mean([s["loss"] for s in steps])),
                   "train_acc": float(np.mean([s["reward_acc"] for s in steps])),
                   "grad_norm": float(np.mean([s["grad_norm"] for s in steps])),
                   **self.evaluate(val, val_ex), "seconds": time.time() - t0}
            record(row)
            if row["val_loss"] < best:
                best, bad = row["val_loss"], 0
                self.save_checkpoint(os.path.join(cfg.out_dir, "best.pt"),
                                     epoch=epoch, val_loss=best)
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
        log.close()
        return history


def _env_info() -> dict:
    import esm

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5).stdout.strip() or None
    except Exception:
        sha = None
    return {"torch": torch.__version__, "numpy": np.__version__, "esm": getattr(esm, "__version__", "?"),
            "python": platform.python_version(), "git_commit": sha}
