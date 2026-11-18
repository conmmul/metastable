"""Model-level checks for the differentiable scoring path.

The central claim this file defends: confdpo.scoring.token_log_probs returns
exactly what esm.inverse_folding.util.get_sequence_loss returns, while keeping
the autograd graph that esm discards. If that parity ever breaks, a model
trained in Phase 2 would no longer be comparable to the Phase 1 zero-shot
numbers, and nothing else would notice.

Needs the vanilla ESM-IF1 checkpoint; skipped when it is absent.
"""

import os

import numpy as np
import pytest

pytest.importorskip("biotite", reason="needs the dpo env")
torch = pytest.importorskip("torch")
esm = pytest.importorskip("esm")

from confdpo.scoring import (  # noqa: E402
    DifferentialScorer,
    StructureInputs,
    encode_structure,
    prepare_structure,
    sequence_log_likelihood,
    token_log_probs,
)
from confdpo.structure import load_complex, project_onto_grid, union_numbering  # noqa: E402

WEIGHTS = os.environ.get(
    "CONFDPO_ESMIF_WEIGHTS", "/home/cmm8727/metastable/weights/esm_if1_gvp4_t16_142M_UR50.pt"
)


@pytest.fixture(scope="module")
def model_and_alphabet():
    if not os.path.exists(WEIGHTS):
        pytest.skip(f"ESM-IF1 weights not found at {WEIGHTS}")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(WEIGHTS)
    model = model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, alphabet


@pytest.fixture
def single_chain(helix_pdb):
    path, seq, omit = helix_pdb
    chain = load_complex(path, ["A"])["A"]
    grid = list(range(1, 25))
    projected, coords = project_onto_grid(chain, grid)
    return path, grid, projected, coords.astype(np.float32)


def test_token_log_probs_matches_esm_exactly(model_and_alphabet, single_chain):
    """Parity with upstream, position by position."""
    from esm.inverse_folding.util import get_sequence_loss

    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain

    with torch.no_grad():
        mine = token_log_probs(model, alphabet, seq, coords=coords).cpu().numpy()
    theirs, _ = get_sequence_loss(model, alphabet, coords, seq)

    assert mine.shape == (len(seq),), "one log-prob per residue, no bos/eos slot"
    np.testing.assert_allclose(mine, -theirs, rtol=0, atol=1e-5)


def test_mean_reduction_matches_esm_score_sequence(model_and_alphabet, single_chain):
    from esm.inverse_folding.util import score_sequence

    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain

    with torch.no_grad():
        lp = token_log_probs(model, alphabet, seq, coords=coords)
        mine = sequence_log_likelihood(lp, reduction="mean").item()
    ll_fullseq, _ = score_sequence(model, alphabet, coords, seq)
    assert mine == pytest.approx(float(ll_fullseq), abs=1e-5)


def test_sum_reduction_has_the_sign_upstream_loses(model_and_alphabet, single_chain):
    """upstream score.py's --sum branch sums the cross-entropy, so its 'score'
    is a positive NLL while its averaging branch is a negative log-likelihood.
    Ours is a log-likelihood in both cases: higher is better, always."""
    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain

    with torch.no_grad():
        lp = token_log_probs(model, alphabet, seq, coords=coords)
        total = sequence_log_likelihood(lp, reduction="sum").item()
        mean = sequence_log_likelihood(lp, reduction="mean").item()

    assert total < 0, "a summed log-likelihood is negative"
    assert total == pytest.approx(mean * len(seq), rel=1e-5)


def test_cached_encoder_output_gives_identical_scores(model_and_alphabet, single_chain):
    """Encoding once per structure must not change the numbers."""
    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain
    device = next(model.parameters()).device

    with torch.no_grad():
        fresh = token_log_probs(model, alphabet, seq, coords=coords)
        cached_enc = encode_structure(model, alphabet, coords, device)
        reused_a = token_log_probs(model, alphabet, seq, encoder_out=cached_enc)
        other = seq[:5] + ("A" if seq[5] != "A" else "G") + seq[6:]
        _ = token_log_probs(model, alphabet, other, encoder_out=cached_enc)
        reused_b = token_log_probs(model, alphabet, seq, encoder_out=cached_enc)

    np.testing.assert_allclose(fresh.cpu().numpy(), reused_a.cpu().numpy(), atol=1e-6)
    np.testing.assert_allclose(
        reused_a.cpu().numpy(), reused_b.cpu().numpy(), atol=0,
        err_msg="decoding consumed or mutated the cached encoder output",
    )


def test_gradients_reach_model_parameters(model_and_alphabet, single_chain):
    """The whole point of not calling esm's helper: the graph survives."""
    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain

    target = model.decoder.layers[-1].fc2.weight
    was = target.requires_grad
    target.requires_grad_(True)
    try:
        lp = token_log_probs(model, alphabet, seq, coords=coords)
        sequence_log_likelihood(lp, reduction="sum").backward()
        assert target.grad is not None
        assert torch.isfinite(target.grad).all()
        assert target.grad.abs().sum().item() > 0
    finally:
        target.grad = None
        target.requires_grad_(was)


def test_scores_are_finite_on_a_chain_with_unresolved_residues(model_and_alphabet, single_chain):
    """Residues 9 and 10 carry inf coordinates; the model must still score them."""
    model, alphabet = model_and_alphabet
    _, grid, seq, coords = single_chain
    assert np.isinf(coords[[8, 9]]).all(), "fixture should leave 9 and 10 unresolved"
    with torch.no_grad():
        lp = token_log_probs(model, alphabet, seq, coords=coords)
    assert torch.isfinite(lp).all()


def test_mask_restricts_the_sum_without_changing_context(model_and_alphabet, single_chain):
    model, alphabet = model_and_alphabet
    _, _, seq, coords = single_chain
    with torch.no_grad():
        lp = token_log_probs(model, alphabet, seq, coords=coords)
    mask = np.zeros(len(seq), dtype=bool)
    mask[[0, 3, 7]] = True
    masked = sequence_log_likelihood(lp, mask=mask, reduction="sum").item()
    assert masked == pytest.approx(lp[[0, 3, 7]].sum().item(), abs=1e-6)
    with pytest.raises(ValueError, match="selects no positions"):
        sequence_log_likelihood(lp, mask=np.zeros(len(seq), dtype=bool))


def test_context_chains_change_the_score(model_and_alphabet, helix_pdb):
    """A trimer's neighbouring protomers enter only through the encoder, but
    they must enter: scoring one chain in isolation is not the same thing."""
    model, alphabet = model_and_alphabet
    path, _, _ = helix_pdb
    grid = list(range(1, 25))

    alone = prepare_structure(path, grid, target_chain="A", name="alone")
    with_b = prepare_structure(path, grid, target_chain="A", context_chains=["B"], name="withB")
    assert with_b.coords.shape[0] == alone.coords.shape[0] + 10 + len(grid)
    assert with_b.target_len == alone.target_len == len(grid)

    seq = project_onto_grid(load_complex(path, ["A"])["A"], grid)[0]
    with torch.no_grad():
        a = token_log_probs(model, alphabet, seq, coords=alone.coords).sum().item()
        b = token_log_probs(model, alphabet, seq, coords=with_b.coords).sum().item()
    assert a != pytest.approx(b, abs=1e-4)


def test_differential_vanishes_when_both_structures_are_the_same(model_and_alphabet, helix_pdb):
    """D(y) = L(y,X_pre) - L(y,X_post) must be exactly zero if X_pre == X_post,
    for every sequence. This is the identity the whole design rests on."""
    model, alphabet = model_and_alphabet
    path, _, _ = helix_pdb
    grid = list(range(1, 25))
    wt = project_onto_grid(load_complex(path, ["A"])["A"], grid)[0]

    scorer = DifferentialScorer(
        model=model,
        alphabet=alphabet,
        pre=prepare_structure(path, grid, "A", name="pre"),
        post=prepare_structure(path, grid, "A", name="post"),
        wt_seq=wt,
    )
    for variant in (wt, "A" + wt[1:], wt[:12] + "W" + wt[13:]):
        with torch.no_grad():
            assert scorer.differential(variant).item() == pytest.approx(0.0, abs=1e-4)


def test_wildtype_normalization_is_zero_for_the_wildtype(model_and_alphabet, helix_pdb):
    model, alphabet = model_and_alphabet
    path, _, _ = helix_pdb
    grid = list(range(1, 25))
    wt = project_onto_grid(load_complex(path, ["A"])["A"], grid)[0]
    scorer = DifferentialScorer(
        model=model, alphabet=alphabet,
        pre=prepare_structure(path, grid, "A", name="pre"),
        post=prepare_structure(path, grid, "A", name="post"),
        wt_seq=wt,
    )
    with torch.no_grad():
        assert scorer.normalized(wt, scorer.pre).item() == pytest.approx(0.0, abs=1e-5)


def test_grid_mismatch_between_conformations_is_refused(model_and_alphabet, helix_pdb):
    model, alphabet = model_and_alphabet
    path, _, _ = helix_pdb
    wt = project_onto_grid(load_complex(path, ["A"])["A"], list(range(1, 25)))[0]
    with pytest.raises(ValueError, match="grids differ|target length"):
        DifferentialScorer(
            model=model, alphabet=alphabet,
            pre=prepare_structure(path, list(range(1, 25)), "A", name="pre"),
            post=prepare_structure(path, list(range(1, 24)), "A", name="post"),
            wt_seq=wt,
        )


def test_sequence_length_must_match_the_grid(model_and_alphabet, helix_pdb):
    model, alphabet = model_and_alphabet
    path, _, _ = helix_pdb
    grid = list(range(1, 25))
    wt = project_onto_grid(load_complex(path, ["A"])["A"], grid)[0]
    scorer = DifferentialScorer(
        model=model, alphabet=alphabet,
        pre=prepare_structure(path, grid, "A", name="pre"),
        post=prepare_structure(path, grid, "A", name="post"),
        wt_seq=wt,
    )
    with pytest.raises(ValueError, match="sequence length"):
        scorer.log_likelihood(wt[:-1], scorer.pre)
