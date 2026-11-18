"""Run the interface diagnostic on a variant table.

The label column must already be a log-ratio oriented so that higher = more
prefusion; this script does not transform ratios (that depends on the ratio
definition, which the loader does not assume).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo import diagnostics as D
from confdpo.data import validate_variants
from confdpo.structure import load_complex, union_numbering
from confdpo.trainer import TrainConfig, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--variant-col", default="variant")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--chains", nargs="+", required=True, help="all protomer chain IDs, e.g. A B C")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--cutoff", type=float, default=10.0)
    ap.add_argument("--init", default="vanilla", choices=["vanilla", "proteindpo"])
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mask-mode", default="both", choices=["both", "all"])
    ap.add_argument("--out", default="results/interface_diagnostic")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    pre_chains = load_complex(a.pre, a.chains)
    post_chains = load_complex(a.post, a.chains)
    ref = a.chains[0]
    grid = union_numbering(pre_chains[ref], post_chains[ref])

    table = pd.read_csv(a.variants).rename(columns={a.variant_col: "variant", a.label_col: "label"})
    res = validate_variants(table, pre_chains[ref], post_chains[ref], grid, offset=a.offset)
    print(res.report())
    res.dropped.to_csv(os.path.join(a.out, "dropped.csv"), index=False)
    clean = res.clean[res.clean["n_mut"] > 0].reset_index(drop=True)

    f_pre = D.interface_flags(a.pre, grid, a.chains, a.chains, a.cutoff)
    f_post = D.interface_flags(a.post, grid, a.chains, a.chains, a.cutoff)
    pc = D.position_classes(f_pre, f_post, grid)
    print("interface residues (cutoff %.1f A): pre %d, post %d, shared %d, differ %d" % (
        a.cutoff, f_pre.sum(), f_post.sum(), (f_pre & f_post).sum(), (f_pre ^ f_post).sum()))
    clean["stratum"] = [D.variant_stratum(p, pc) for p in clean["positions"]]
    clean["group"] = [min(p) for p in clean["positions"]]
    print(clean["stratum"].value_counts().to_string())

    cfg = TrainConfig(init=a.init, device=a.device,
                      vanilla_weights=os.path.join(a.weights_dir, "esm_if1_gvp4_t16_142M_UR50.pt"),
                      dpo_weights=os.path.join(a.weights_dir, "paired_weights.pt"))
    model, alphabet = load_model(cfg)
    model.eval()
    mask = res.both_resolved if a.mask_mode == "both" else None
    scores = D.context_ablation(model, alphabet, a.pre, a.post, grid, res.wt_seq,
                                clean["seq"].tolist(), a.chains, a.chains, mask)
    full = pd.concat([clean.drop(columns=["positions"]), scores], axis=1)
    full.to_csv(os.path.join(a.out, "scores.csv"), index=False)

    rep = D.stratified_report(full, ["differential_ctx", "differential_alone"])
    eff = D.context_effect_by_stratum(full)
    rep.to_csv(os.path.join(a.out, "stratified_spearman.csv"), index=False)
    eff.to_csv(os.path.join(a.out, "context_effect.csv"), index=False)
    json.dump({"init": a.init, "cutoff": a.cutoff, "mask_mode": a.mask_mode, "chains": a.chains,
               "offset": a.offset}, open(os.path.join(a.out, "settings.json"), "w"), indent=2)
    pd.set_option("display.width", 140)
    print("\nContext effect on the differential (|ctx - alone|):\n", eff.round(3).to_string(index=False))
    print("\nSpearman vs label (95% CI resampling positions):\n", rep.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
