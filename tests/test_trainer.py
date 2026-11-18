"""Trainer checks. The gate is test_init_reproduces_phase1_scores: a
reference-initialized trainer must give exactly the differential scores the
Phase 1 scorer gives, otherwise a trained model is not comparable to zero-shot.
"""

import copy
import json
import math
import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("biotite", reason="needs the dpo env")
torch = pytest.importorskip("torch")
esm = pytest.importorskip("esm")

from conftest import HELIX_SEQ  # noqa: E402
from confdpo.pairs import Example  # noqa: E402
from confdpo.scoring import DifferentialScorer, prepare_structure  # noqa: E402
from confdpo.structure import load_complex, union_numbering  # noqa: E402
from confdpo.trainer import (  # noqa: E402
    ConformationDPOTrainer, TrainConfig, apply_scope, load_trainable, perturb,
)

WEIGHTS = os.environ.get(
    "CONFDPO_ESMIF_WEIGHTS", "/home/cmm8727/metastable/weights/esm_if1_gvp4_t16_142M_UR50.pt"
)
LOG2 = math.log(2.0)


@pytest.fixture(scope="module")
def base():
    if not os.path.exists(WEIGHTS):
        pytest.skip(f"weights not found at {WEIGHTS}")
    model, alphabet = esm.pretrained.load_model_and_alphabet_local(WEIGHTS)
    return model.eval(), alphabet


@pytest.fixture
def setup(base, helix_pair_pdbs):
    pre_path, post_path = helix_pair_pdbs
    pre_c = load_complex(pre_path, ["A"])["A"]
    post_c = load_complex(post_path, ["A"])["A"]
    grid = union_numbering(pre_c, post_c)
    pre = prepare_structure(pre_path, grid, "A", ["B"], name="pre")
    post = prepare_structure(post_path, grid, "A", ["B"], name="post")
    both = np.array([r in pre_c.residue_map() and r in post_c.residue_map() for r in grid])
    assert 0 < both.sum() < len(grid)
    return pre, post, both, grid


def make(base, setup, tmp_path, **kw):
    model, alphabet = base
    pre, post, both, _ = setup
    cfg = TrainConfig(device="cpu", out_dir=str(tmp_path / "run"), **kw)
    return ConformationDPOTrainer(cfg, copy.deepcopy(model), alphabet, pre, post, both)


def variants(n, seed=0):
    rng = np.random.default_rng(seed)
    aas = "ACDEFGHIKLMNPQRSTVWY"
    out = {HELIX_SEQ}
    while len(out) < n:
        s = list(HELIX_SEQ)
        for p in rng.choice(24, size=int(rng.integers(1, 3)), replace=False):
            s[p] = rng.choice(list(aas))
        out.add("".join(s))
    return sorted(out)


def frame(n, seed=0):
    seqs = variants(n, seed)
    rng = np.random.default_rng(seed + 5)
    return pd.DataFrame({"seq": seqs, "label": rng.normal(0, 1, len(seqs))})


# ---------------------------------------------------------------- invariants
@pytest.mark.parametrize("sigma", [0.0, 0.1])
def test_reference_init_gives_zero_rewards_and_log2_loss(base, setup, tmp_path, sigma):
    """theta == ref => every reward is 0 => paired loss is log 2. With noise on,
    the reference runs online on the same noisy coordinates, so this must hold
    there too."""
    t = make(base, setup, tmp_path, noise_sigma=sigma, init="vanilla")
    seqs = variants(4)
    t.precompute_reference(seqs)
    ctx = t.make_context(True, np.random.default_rng(0))
    with torch.no_grad():
        r = t.rewards(seqs, ctx)
        loss, _ = t.example_loss(Example((seqs[0], seqs[1]), (1.0, 0.0)), ctx)
    assert r.abs().max().item() < 1e-4
    assert loss.item() == pytest.approx(LOG2, abs=1e-4)


def test_weighted_loss_is_logK_at_init(base, setup, tmp_path):
    t = make(base, setup, tmp_path, mode="weighted", group_size=3, noise_sigma=0.0, init="vanilla")
    seqs = variants(3)
    t.precompute_reference(seqs)
    ctx = t.make_context(False)
    with torch.no_grad():
        loss, _ = t.example_loss(Example(tuple(seqs), (1.0, 0.0, -1.0)), ctx)
    assert loss.item() == pytest.approx(math.log(3), abs=1e-4)


@pytest.mark.parametrize("mask_mode", ["all", "both"])
def test_init_reproduces_phase1_scores(base, setup, tmp_path, mask_mode):
    """THE GATE. D(y) = [L(y,pre)-L(wt,pre)] - [L(y,post)-L(wt,post)] computed
    through the trainer's own log-likelihood path must equal the Phase 1
    DifferentialScorer, and the cached reference must equal the policy at init."""
    model, alphabet = base
    pre, post, both, _ = setup
    t = make(base, setup, tmp_path, noise_sigma=0.0, mask_mode=mask_mode, init="vanilla")
    scorer = DifferentialScorer(
        model=model, alphabet=alphabet, pre=pre, post=post, wt_seq=HELIX_SEQ,
        score_mask=both if mask_mode == "both" else None,
    )
    seqs = variants(5)
    t.precompute_reference(seqs + [HELIX_SEQ])
    ctx = t.make_context(False)
    with torch.no_grad():
        wt_pre, wt_post = t._policy_ll(HELIX_SEQ, ctx)
        for s in seqs:
            pre_ll, post_ll = t._policy_ll(s, ctx)
            mine = float((pre_ll - wt_pre) - (post_ll - wt_post))
            assert mine == pytest.approx(float(scorer.differential(s)), abs=1e-4)
            assert t.ref_cache[s] == pytest.approx((float(pre_ll), float(post_ll)), abs=1e-4)


def test_proteindpo_init_differs_from_vanilla(base, setup, tmp_path):
    """The init flag must actually change the model (and hence the reference)."""
    wpath = os.path.join(os.path.dirname(WEIGHTS), "paired_weights.pt")
    if not os.path.exists(wpath):
        pytest.skip("paired_weights.pt not present")
    from confdpo.trainer import load_model
    cfg_v = TrainConfig(init="vanilla", vanilla_weights=WEIGHTS, dpo_weights=wpath, device="cpu")
    cfg_d = TrainConfig(init="proteindpo", vanilla_weights=WEIGHTS, dpo_weights=wpath, device="cpu")
    mv, _ = load_model(cfg_v)
    md, _ = load_model(cfg_d)
    name = "decoder.layers.0.fc1.weight"
    assert not torch.equal(dict(mv.named_parameters())[name], dict(md.named_parameters())[name])


# ------------------------------------------------------------------- training
def test_training_raises_winner_reward_and_lowers_loss(base, setup, tmp_path):
    """Gradient-sign check on the real model: repeated steps on fixed pairs must
    pull winners above losers and push the loss under log 2."""
    t = make(base, setup, tmp_path, noise_sigma=0.0, init="vanilla", lr=1e-3, beta=1.0,
             train_scope="decoder_last:1")
    seqs = variants(6)
    t.precompute_reference(seqs)
    exs = [Example((seqs[0], seqs[1]), (1.0, 0.0)), Example((seqs[2], seqs[3]), (1.0, 0.0)),
           Example((seqs[4], seqs[5]), (1.0, 0.0))]
    rng = np.random.default_rng(0)
    first = t.train_step(exs, rng)["loss"]
    for _ in range(8):
        last = t.train_step(exs, rng)
    assert first == pytest.approx(LOG2, abs=1e-4)
    assert last["loss"] < LOG2 - 0.01
    assert last["reward_acc"] == 1.0 and last["margin"] > 0


def test_frozen_encoder_is_untouched_and_decoder_moves(base, setup, tmp_path):
    t = make(base, setup, tmp_path, noise_sigma=0.0, init="vanilla", lr=1e-3, beta=1.0)
    assert not t.encoder_trainable
    enc0 = {n: p.detach().clone() for n, p in t.model.encoder.named_parameters()}
    dec0 = {n: p.detach().clone() for n, p in t.model.decoder.named_parameters()}
    seqs = variants(2)
    t.precompute_reference(seqs)
    t.train_step([Example((seqs[0], seqs[1]), (1.0, 0.0))], np.random.default_rng(0))
    assert all(torch.equal(p, enc0[n]) for n, p in t.model.encoder.named_parameters())
    assert any(not torch.equal(p, dec0[n]) for n, p in t.model.decoder.named_parameters())
    ref_dec = dict(t.ref.decoder.named_parameters())
    assert all(torch.equal(dec0[n], ref_dec[n]) for n in dec0), "reference must not move"
    assert any(not torch.equal(p, ref_dec[n]) for n, p in t.model.decoder.named_parameters()), \
        "policy decoder should now differ from the frozen reference"


def test_checkpoint_round_trip_reproduces_rewards(base, setup, tmp_path):
    t = make(base, setup, tmp_path, noise_sigma=0.0, init="vanilla", lr=1e-3, beta=1.0,
             train_scope="decoder_last:1")
    seqs = variants(4)
    t.precompute_reference(seqs)
    t.train_step([Example((seqs[0], seqs[1]), (1.0, 0.0))], np.random.default_rng(0))
    os.makedirs(t.cfg.out_dir, exist_ok=True)
    path = os.path.join(t.cfg.out_dir, "ck.pt")
    t.save_checkpoint(path, epoch=1)
    with torch.no_grad():
        before = t.rewards(seqs, t.make_context(False))

    fresh = make(base, setup, tmp_path, noise_sigma=0.0, init="vanilla", beta=1.0,
                 train_scope="decoder_last:1")
    fresh.precompute_reference(seqs)
    with torch.no_grad():
        assert fresh.rewards(seqs, fresh.make_context(False)).abs().max() < 1e-4
    load_trainable(fresh.model, path)
    with torch.no_grad():
        after = fresh.rewards(seqs, fresh.make_context(False))
    torch.testing.assert_close(after, before, atol=1e-4, rtol=1e-5)


def test_evaluation_is_deterministic(base, setup, tmp_path):
    t = make(base, setup, tmp_path, noise_sigma=0.1, init="vanilla")
    f = frame(8)
    t.precompute_reference(f["seq"])
    ex = [Example((f["seq"][0], f["seq"][1]), (1.0, 0.0))]
    a, b = t.evaluate(f, ex), t.evaluate(f, ex)
    assert a == b


def test_fit_end_to_end_writes_logs_and_best_checkpoint(base, setup, tmp_path):
    t = make(base, setup, tmp_path, noise_sigma=0.1, init="vanilla", lr=1e-3, beta=1.0,
             epochs=2, batch_size=4, min_gap=0.3, train_scope="decoder_last:1")
    f = frame(16, seed=3)
    hist = t.fit(f.iloc[:10], f.iloc[10:])
    assert hist[0]["epoch"] == 0 and hist[0]["val_loss"] == pytest.approx(LOG2, abs=1e-4)
    assert len(hist) == 3
    run = t.cfg.out_dir
    rows = [json.loads(l) for l in open(os.path.join(run, "metrics.jsonl"))]
    assert [r["epoch"] for r in rows] == [0, 1, 2]
    assert os.path.exists(os.path.join(run, "best.pt"))
    env = json.load(open(os.path.join(run, "config.json")))["env"]
    assert "torch" in env


def test_fit_refuses_train_val_overlap(base, setup, tmp_path):
    t = make(base, setup, tmp_path, init="vanilla", epochs=1)
    f = frame(10)
    with pytest.raises(ValueError, match="both train and validation"):
        t.fit(f, f.iloc[:3])


def test_fit_refuses_a_shared_position(base, setup, tmp_path):
    """Different sequences at the same position are not independent test cases."""
    t = make(base, setup, tmp_path, init="vanilla", epochs=1)
    f = frame(10)
    f["position"] = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    with pytest.raises(ValueError, match="positions appear in both"):
        t.fit(f.iloc[[0, 2, 4, 6]], f.iloc[[1, 8]])


# ---------------------------------------------------------------------- misc
def test_perturb_leaves_nan_and_inf_alone():
    c = np.zeros((4, 3, 3), dtype=np.float32)
    c[1] = np.inf
    c[2] = np.nan
    out = perturb(c, 0.1, np.random.default_rng(0))
    assert np.isinf(out[1]).all() and np.isnan(out[2]).all()
    assert np.abs(out[0]).max() > 0 and np.abs(out[3]).max() > 0
    assert perturb(c, 0.0, np.random.default_rng(0)) is c


def test_apply_scope(base):
    model = copy.deepcopy(base[0])
    n_layers = len(model.decoder.layers)
    names = [n for n, _ in apply_scope(model, "decoder_last:1")]
    assert names and all(n.startswith(f"decoder.layers.{n_layers - 1}.") for n in names)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    apply_scope(model, "all")
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError):
        apply_scope(model, "decoder_last:999")
    with pytest.raises(ValueError):
        apply_scope(model, "nonsense")


def test_config_validation_and_yaml(tmp_path):
    with pytest.raises(ValueError):
        TrainConfig(mode="nope")
    assert TrainConfig(mode="paired", group_size=5).group_size == 2
    cfg = TrainConfig.from_yaml(os.path.join(os.path.dirname(__file__), "..", "configs",
                                             "train_default.yaml"), lr=1e-5)
    assert cfg.lr == 1e-5 and cfg.betas == (0.9, 0.98) and cfg.beta == 0.1


# ------------------------------------------------------------ pre_only reward
def test_pre_only_reward_is_zero_at_init_and_ignores_the_post_structure(base, setup, tmp_path):
    t = make(base, setup, tmp_path, reward_mode="pre_only", noise_sigma=0.0, init="vanilla")
    assert t.keys == ("pre",)
    seqs = variants(4)
    t.precompute_reference(seqs)
    assert all(len(v) == 1 for v in t.ref_cache.values()), "no postfusion reference is computed"
    ctx = t.make_context(False)
    assert set(ctx.enc) == {"pre"}
    with torch.no_grad():
        assert t.rewards(seqs, ctx).abs().max().item() < 1e-4
        loss, _ = t.example_loss(Example((seqs[0], seqs[1]), (1.0, 0.0)), ctx)
    assert loss.item() == pytest.approx(LOG2, abs=1e-4)


def test_pre_only_training_moves_only_through_the_pre_structure(base, setup, tmp_path):
    """Same weights, same pairs; the two runs differ only in the postfusion
    structure. A pre-only reward must give identical training trajectories."""
    pre, post, both, _ = setup
    other_post = type(post)(coords=post.coords + 3.0, target_len=post.target_len, grid=post.grid, name="post2")
    model, alphabet = base
    seqs = variants(4)
    ex = [Example((seqs[0], seqs[1]), (1.0, 0.0)), Example((seqs[2], seqs[3]), (1.0, 0.0))]

    def run(post_struct):
        cfg = TrainConfig(device="cpu", reward_mode="pre_only", noise_sigma=0.0, init="vanilla",
                          lr=1e-3, beta=1.0, train_scope="decoder_last:1", out_dir=str(tmp_path / "r"))
        tr = ConformationDPOTrainer(cfg, copy.deepcopy(model), alphabet, pre, post_struct, both)
        tr.precompute_reference(seqs)
        rng = np.random.default_rng(0)
        return [tr.train_step(ex, rng)["loss"] for _ in range(3)]

    a, b = run(post), run(other_post)
    assert a[0] == pytest.approx(LOG2, abs=1e-4) and a[-1] < a[0]
    assert a == pytest.approx(b, abs=1e-6)


def test_reward_mode_validation():
    with pytest.raises(ValueError, match="reward_mode"):
        TrainConfig(reward_mode="post_only")
