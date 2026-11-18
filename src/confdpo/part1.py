"""The Part 1 score table, shared by the baseline, control and summary scripts."""
import os

import numpy as np
import pandas as pd

from .evaluation import mutant_residue_baseline, oof_ridge
from .features import substitution_features

__all__ = ["load_part1"]


def load_part1(phase1: str = "results/phase1", part1: str = "results/part1"):
    """Return (frame, scores, raw_feature_names).

    scores: {name: (group, array)}; every array is oriented so that a higher
    value is the model's/baseline's claim of "more pre-favouring" (single-
    feature baselines are not re-oriented here; see part1_baselines).
    Out-of-fold entries use the Phase 1 position-held-out folds.
    """
    f = pd.read_csv(os.path.join(phase1, "clean.csv"))
    y, folds = f["label"].to_numpy(), f["fold"].to_numpy()
    sv, sp = (pd.read_csv(os.path.join(phase1, f"scores_{k}.csv")) for k in ("vanilla", "proteindpo"))
    ev, ep = (pd.read_csv(os.path.join(part1, f"extra_{k}.csv")) for k in ("vanilla", "proteindpo"))
    for d in (sv, sp, ev, ep):
        assert (d["variant"] == f["variant"]).all(), "score/variant order mismatch"

    S = {}
    def add(group, name, x):
        S[name] = (group, np.asarray(x, float))

    add("model", "base ESM-IF1: pre-only", sv.pre_ctx); add("model", "base ESM-IF1: post-only", sv.post_ctx)
    add("model", "base ESM-IF1: contrast (no ref. correction)", sv.differential_ctx)
    add("model", "ProteinDPO: pre-only", sp.pre_ctx); add("model", "ProteinDPO: post-only", sp.post_ctx)
    add("model", "ProteinDPO: contrast (no ref. correction)", sp.differential_ctx)
    add("model", "ref-corrected pre-only (DPO - base)", sp.pre_ctx - sv.pre_ctx)
    add("model", "ref-corrected post-only (DPO - base)", sp.post_ctx - sv.post_ctx)
    add("model", "ref-corrected contrast (DPO - base)", sp.differential_ctx - sv.differential_ctx)
    add("control", "base ESM-IF1: contrast, matched coverage", ev.matched_diff)
    add("control", "ProteinDPO: contrast, matched coverage", ep.matched_diff)
    add("control", "base ESM-IF1: pre-only, matched coverage", ev.matched_pre)
    add("control", "structure-blind ESM-IF1 (coords masked), base", ev.blind_ll)
    add("control", "structure-blind ESM-IF1 (coords masked), DPO", ep.blind_ll)

    feats = substitution_features(f["wt_aa"], f["mut_aa"])
    raw_feat = {"BLOSUM62": feats.blosum62, "delta hydropathy": feats.d_hydropathy,
                "delta volume": feats.d_volume, "delta charge": feats.d_charge}
    for name, x in raw_feat.items():
        add("baseline", name, x)
    F = feats.to_numpy()
    add("baseline", "simple features (ridge, out-of-fold)", oof_ridge(F, y, folds))
    add("baseline", "mutant residue mean (out-of-fold)", mutant_residue_baseline(f["mut_aa"], y, folds))
    vp, vpost, dp, dpost = sv.pre_ctx.to_numpy(), sv.post_ctx.to_numpy(), sp.pre_ctx.to_numpy(), sp.post_ctx.to_numpy()
    add("learned", "ridge: simple + base pre-only", oof_ridge(np.c_[F, vp], y, folds))
    add("learned", "ridge: simple + base pre + post", oof_ridge(np.c_[F, vp, vpost], y, folds))
    add("learned", "ridge: simple + DPO pre-only", oof_ridge(np.c_[F, dp], y, folds))
    add("learned", "ridge: simple + DPO pre + post", oof_ridge(np.c_[F, dp, dpost], y, folds))
    # raw components kept for the controls
    S["_components"] = {"base_pre": vp, "base_post": vpost, "dpo_pre": dp, "dpo_post": dpost,
                        "matched_base_pre": ev.matched_pre.to_numpy(), "matched_base_post": ev.matched_post.to_numpy(),
                        "matched_dpo_pre": ep.matched_pre.to_numpy(), "matched_dpo_post": ep.matched_post.to_numpy()}
    return f, S, list(raw_feat)
