"""Preference losses for conformation-differential DPO.

The reward for a variant sequence y is the conformation-differential quantity
defined in the project brief:

    r(y) = beta * [ (log p_theta(y|X_pre)  - log p_ref(y|X_pre))
                  - (log p_theta(y|X_post) - log p_ref(y|X_post)) ]

The partition functions Z(X_pre) and Z(X_post) do not depend on y, so
differences r(y_w) - r(y_l) are well defined even though r(y) alone carries an
arbitrary additive constant. Every loss here depends on r only through such
differences (paired) or through a softmax over a candidate set (weighted),
which is likewise shift invariant. That invariance is asserted in the tests.

Nothing in this module touches a model: it consumes precomputed log-likelihood
tensors so the objectives can be unit tested without a GPU or a structure.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "differential_reward",
    "paired_dpo_loss",
    "weighted_dpo_loss",
]


def differential_reward(
    policy_pre: Tensor,
    policy_post: Tensor,
    ref_pre: Tensor,
    ref_post: Tensor,
    beta: float = 0.1,
) -> Tensor:
    """Conformation-differential DPO reward.

    Each argument is a tensor of summed sequence log-likelihoods with the same
    shape; the returned tensor has that shape. "pre"/"post" are the prefusion
    and postfusion backbones, "policy"/"ref" the trained and frozen models.

    A positive reward means the policy has shifted probability mass toward the
    prefusion backbone relative to the reference, for that sequence.
    """
    for name, t in (
        ("policy_post", policy_post),
        ("ref_pre", ref_pre),
        ("ref_post", ref_post),
    ):
        if t.shape != policy_pre.shape:
            raise ValueError(
                f"{name} has shape {tuple(t.shape)}, expected {tuple(policy_pre.shape)}"
            )
    pre = policy_pre - ref_pre
    post = policy_post - ref_post
    return beta * (pre - post)


def paired_dpo_loss(
    reward_w: Tensor,
    reward_l: Tensor,
    reduction: str = "mean",
) -> Tensor:
    """Paired DPO loss, -log sigmoid(r_w - r_l).

    Args:
        reward_w: rewards of the preferred ("winner") sequences, shape (B,).
        reward_l: rewards of the dispreferred sequences, shape (B,).
        reduction: "mean", "sum" or "none".

    At initialization, where theta == ref, every reward is exactly 0 and the
    loss is log 2 ~= 0.6931.
    """
    if reward_w.shape != reward_l.shape:
        raise ValueError(
            f"shape mismatch: reward_w {tuple(reward_w.shape)} vs "
            f"reward_l {tuple(reward_l.shape)}"
        )
    # -log sigmoid(x) == softplus(-x), which is stable for large |x|.
    per_example = F.softplus(-(reward_w - reward_l))
    return _reduce(per_example, reduction)


def weighted_dpo_loss(
    rewards: Tensor,
    labels: Tensor,
    label_temperature: float = 0.1,
    reward_temperature: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """Weighted DPO loss (Algorithm 4 of the ProteinDPO paper).

    Cross-entropy between a target distribution over a candidate set, given by
    softmax(labels / label_temperature), and the model distribution
    softmax(rewards / reward_temperature).

    Args:
        rewards: shape (B, K), differential rewards for K candidates per group.
        labels: shape (B, K), experimental labels, higher = more preferred.
        label_temperature: T in the paper; smaller sharpens toward the best
            label in each group.
        reward_temperature: divides the rewards before the softmax. The paper's
            description is ambiguous about whether T is applied to the rewards
            as well as the labels, so this is explicit and configurable; 1.0
            leaves beta as the only scale on the reward side.
        reduction: "mean", "sum" or "none" (per-group losses, shape (B,)).

    With theta == ref all rewards are 0, so the model distribution is uniform
    and the loss is log K regardless of the labels.
    """
    if rewards.shape != labels.shape:
        raise ValueError(
            f"shape mismatch: rewards {tuple(rewards.shape)} vs "
            f"labels {tuple(labels.shape)}"
        )
    if rewards.ndim != 2:
        raise ValueError(f"expected rewards of shape (B, K), got {tuple(rewards.shape)}")
    if label_temperature <= 0 or reward_temperature <= 0:
        raise ValueError("temperatures must be positive")

    target = torch.softmax(labels / label_temperature, dim=-1)
    log_model = torch.log_softmax(rewards / reward_temperature, dim=-1)
    per_group = -(target * log_model).sum(dim=-1)
    return _reduce(per_group, reduction)


def _reduce(values: Tensor, reduction: str) -> Tensor:
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "none":
        return values
    raise ValueError(f"unknown reduction {reduction!r}")
