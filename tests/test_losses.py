"""Sanity and gradient checks for the preference objectives.

These are the Phase 2 loss checks the brief asks for. They need only torch, so
they run without weights, a GPU or a structure.
"""

import math

import pytest
import torch

from confdpo.losses import differential_reward, paired_dpo_loss, weighted_dpo_loss

LOG2 = math.log(2.0)


def test_reward_is_zero_when_policy_equals_reference():
    """At initialization theta == ref, so every differential reward vanishes."""
    pre = torch.tensor([-120.0, -131.5, -98.25])
    post = torch.tensor([-117.0, -140.0, -101.0])
    r = differential_reward(pre, post, pre.clone(), post.clone(), beta=0.1)
    assert torch.allclose(r, torch.zeros(3), atol=1e-7)


def test_reward_sign_follows_prefusion_preference():
    """A policy that raises p(y|pre) and lowers p(y|post) earns a positive reward."""
    ref_pre = torch.tensor([-100.0])
    ref_post = torch.tensor([-100.0])
    better = differential_reward(ref_pre + 2.0, ref_post - 1.0, ref_pre, ref_post, beta=0.1)
    worse = differential_reward(ref_pre - 2.0, ref_post + 1.0, ref_pre, ref_post, beta=0.1)
    assert better.item() == pytest.approx(0.1 * 3.0)
    assert worse.item() == pytest.approx(-0.1 * 3.0)


def test_paired_loss_is_log2_at_initialization():
    """theta == ref gives zero rewards, hence -log sigmoid(0) = log 2."""
    zeros = torch.zeros(8)
    assert paired_dpo_loss(zeros, zeros).item() == pytest.approx(LOG2, abs=1e-6)


def test_paired_loss_decreases_as_the_winner_pulls_ahead():
    gaps = [-2.0, -0.5, 0.0, 0.5, 2.0]
    losses = [paired_dpo_loss(torch.tensor([g]), torch.tensor([0.0])).item() for g in gaps]
    assert losses == sorted(losses, reverse=True)
    assert losses[2] == pytest.approx(LOG2, abs=1e-6)


def test_paired_loss_gradient_signs():
    """Descent must raise the winner's reward and lower the loser's."""
    rw = torch.tensor([0.3], requires_grad=True)
    rl = torch.tensor([0.1], requires_grad=True)
    paired_dpo_loss(rw, rl).backward()
    assert rw.grad.item() < 0, "loss should fall as the winner's reward rises"
    assert rl.grad.item() > 0, "loss should rise as the loser's reward rises"
    assert rw.grad.item() == pytest.approx(-rl.grad.item())


def test_paired_loss_is_invariant_to_a_shift_in_both_rewards():
    """r(y) carries an arbitrary additive constant from Z(X); the loss must not see it."""
    rw = torch.tensor([0.7, -0.2])
    rl = torch.tensor([0.1, 0.4])
    base = paired_dpo_loss(rw, rl)
    for shift in (-50.0, 3.5, 1e3):
        assert paired_dpo_loss(rw + shift, rl + shift).item() == pytest.approx(base.item(), abs=1e-5)


def test_paired_loss_is_stable_at_large_margins():
    """softplus(-x) must not overflow where a naive -log(sigmoid(x)) would."""
    big = paired_dpo_loss(torch.tensor([-200.0]), torch.tensor([0.0]))
    assert torch.isfinite(big) and big.item() == pytest.approx(200.0, rel=1e-6)
    tiny = paired_dpo_loss(torch.tensor([200.0]), torch.tensor([0.0]))
    assert torch.isfinite(tiny) and tiny.item() < 1e-30


def test_weighted_loss_is_logK_at_initialization():
    """Zero rewards give a uniform model distribution, so the loss is log K
    whatever the labels say."""
    for k in (2, 4, 8):
        rewards = torch.zeros(3, k)
        labels = torch.randn(3, k)
        got = weighted_dpo_loss(rewards, labels, label_temperature=0.1).item()
        assert got == pytest.approx(math.log(k), abs=1e-6)


def test_weighted_loss_is_minimized_when_rewards_match_labels():
    labels = torch.tensor([[2.0, 0.0, -1.0]])
    t = 0.5
    aligned = labels / t  # reproduces the target distribution exactly
    assert weighted_dpo_loss(aligned, labels, label_temperature=t, reward_temperature=1.0).item() < \
        weighted_dpo_loss(-aligned, labels, label_temperature=t, reward_temperature=1.0).item()


def test_weighted_loss_gradient_favours_the_best_labelled_candidate():
    rewards = torch.zeros(1, 3, requires_grad=True)
    labels = torch.tensor([[3.0, 0.0, -3.0]])
    weighted_dpo_loss(rewards, labels, label_temperature=1.0).backward()
    g = rewards.grad[0]
    assert g[0] < 0, "reward of the best-labelled candidate should be pushed up"
    assert g[2] > 0, "reward of the worst-labelled candidate should be pushed down"
    assert g.sum().item() == pytest.approx(0.0, abs=1e-6), "softmax gradients sum to zero"


def test_weighted_loss_is_invariant_to_a_shift_in_rewards():
    rewards = torch.tensor([[0.5, -0.3, 1.2]])
    labels = torch.tensor([[1.0, 0.0, 2.0]])
    base = weighted_dpo_loss(rewards, labels).item()
    assert weighted_dpo_loss(rewards + 100.0, labels).item() == pytest.approx(base, abs=1e-5)


def test_weighted_loss_reduces_to_paired_ordering_for_k2():
    """With K=2 the weighted objective must still prefer the better-labelled
    sequence, so a reward ordering that agrees with the labels scores lower."""
    labels = torch.tensor([[1.0, 0.0]])
    agree = weighted_dpo_loss(torch.tensor([[1.0, -1.0]]), labels)
    disagree = weighted_dpo_loss(torch.tensor([[-1.0, 1.0]]), labels)
    assert agree.item() < disagree.item()


@pytest.mark.parametrize("reduction,expected_shape", [("none", (2,)), ("mean", ()), ("sum", ())])
def test_reductions(reduction, expected_shape):
    out = paired_dpo_loss(torch.zeros(2), torch.zeros(2), reduction=reduction)
    assert out.shape == expected_shape


def test_shape_mismatches_are_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        paired_dpo_loss(torch.zeros(3), torch.zeros(4))
    with pytest.raises(ValueError, match="shape mismatch"):
        weighted_dpo_loss(torch.zeros(2, 3), torch.zeros(2, 4))
    with pytest.raises(ValueError, match="expected rewards of shape"):
        weighted_dpo_loss(torch.zeros(3), torch.zeros(3))
    with pytest.raises(ValueError, match="policy_post"):
        differential_reward(torch.zeros(3), torch.zeros(2), torch.zeros(3), torch.zeros(3))
