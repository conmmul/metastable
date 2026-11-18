"""Phase 1: zero-shot conformation-differential scoring and position-held-out evaluation.

For each model (vanilla ESM-IF1, ProteinDPO) and each trimer-context setting:
  pre   = WT-normalized whole-sequence log-likelihood on the prefusion trimer
  post  = same on the postfusion trimer
  diff  = pre - post          (higher = more pre-favouring, same orientation as the label)
Scores are summed over residues resolved in every protomer of both structures,
and averaged over the three protomers scored in turn as the target.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo import diagnostics as D
from confdpo.dataset import DataSpec, load_dataset
from confdpo.evaluation import (assign_folds, blosum62_baseline, evaluate_score, fold_metrics,
                                mutant_residue_baseline)
from confdpo.trainer import TrainConfig, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--inits", nargs="+", default=["vanilla", "proteindpo"])
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N variants (timing)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5, help="ratio above this = pre-favouring")
    ap.add_argument("--top-frac", type=float, default=0.1)
    ap.add_argument("--cutoff", type=float, default=10.0, help="interface CA-CA cutoff (A)")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    spec = DataSpec.from_yaml(a.spec)
    ds = load_dataset(spec)
    print(ds.report(), flush=True)
    f = ds.frame.copy()
    if (f["n_mut"] != 1).any():
        raise SystemExit("phase1_zero_shot expects single mutants only")
    f["position"] = [p[0] for p in f["positions"]]
    f["wt_aa"], f["mut_aa"] = f["variant"].str[0], f["variant"].str[-1]
    f["positive"] = f["ratio"] > a.threshold
    f["fold"] = assign_folds(f["position"], a.folds, a.seed)
    if a.limit:
        f = f.iloc[: a.limit].reset_index(drop=True)
    f.drop(columns=["positions"]).to_csv(os.path.join(a.out, "clean.csv"), index=False)
    ds.dropped.to_csv(os.path.join(a.out, "dropped.csv"), index=False)
    open(os.path.join(a.out, "report.txt"), "w").write(ds.report() + "\n")
    print(f"{len(f)} variants scored, {f['position'].nunique()} positions, {int(f['positive'].sum())} positive "
          f"(ratio > {a.threshold})", flush=True)

    # interface strata (backbone CA proxy)
    fp = D.interface_flags(ds.pre, ds.grid, ds.protomers, ds.protomers, a.cutoff)
    fq = D.interface_flags(ds.post, ds.grid, ds.protomers, ds.protomers, a.cutoff)
    pc = D.position_classes(fp, fq, ds.grid)
    f["stratum"] = [D.variant_stratum([p], pc) for p in f["position"]]
    f["group"] = f["position"]
    print(f"interface residues @ {a.cutoff} A: pre {int(fp.sum())}, post {int(fq.sum())}, "
          f"shared {int((fp & fq).sum())}, differ {int((fp ^ fq).sum())}", flush=True)
    print(f["stratum"].value_counts().to_string(), flush=True)

    allowed = spec.allowed_differences
    scores = {}
    for init in a.inits:
        cfg = TrainConfig(init=init, device=a.device,
                          vanilla_weights=os.path.join(a.weights_dir, "esm_if1_gvp4_t16_142M_UR50.pt"),
                          dpo_weights=os.path.join(a.weights_dir, "paired_weights.pt"))
        model, alphabet = load_model(cfg)
        model.eval()
        t0 = time.time()
        s = D.context_ablation(model, alphabet, ds.pre, ds.post, ds.grid, ds.wt_seq, f["seq"].tolist(),
                               ds.protomers, ds.protomers, mask=ds.both_resolved, known_differences=allowed)
        print(f"[{init}] scored {len(f)} variants in {time.time() - t0:.0f}s", flush=True)
        out = pd.concat([f[["variant"]].reset_index(drop=True), s], axis=1)
        out.to_csv(os.path.join(a.out, f"scores_{init}.csv"), index=False)
        scores[init] = s
        del model
        import torch; torch.cuda.empty_cache()

    # ---- metrics
    cols = {"differential_ctx": "differential (trimer ctx)", "differential_alone": "differential (protomer alone)",
            "pre_ctx": "pre-only (ctx)", "post_ctx": "post-only (ctx)",
            "pre_alone": "pre-only (alone)", "post_alone": "post-only (alone)"}
    entries = []
    for init, s in scores.items():
        for c, nice in cols.items():
            entries.append((f"{init}: {nice}", s[c].to_numpy()))
    entries.append(("baseline: mutant-residue mean (out-of-fold)",
                    mutant_residue_baseline(f["mut_aa"], f["label"], f["fold"])))
    entries.append(("baseline: BLOSUM62", blosum62_baseline(f["wt_aa"], f["mut_aa"])))

    rows, fold_rows = [], []
    for name, sc in entries:
        m = evaluate_score(sc, f["label"], f["positive"], f["position"], a.top_frac, a.n_boot, a.seed)
        fm = fold_metrics(np.nan_to_num(sc), f["label"], f["positive"], f["fold"])
        rows.append({"score": name, **m, "fold_spearman_min": fm["spearman"].min(),
                     "fold_spearman_max": fm["spearman"].max()})
        fold_rows.append(fm.assign(score=name))
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    pd.concat(fold_rows).to_csv(os.path.join(a.out, "fold_metrics.csv"), index=False)

    # sensitivity: drop stabilizer-site variants and ratio>1 variants
    sens = []
    for init, s in scores.items():
        for tag, keep in (("all", np.ones(len(f), bool)),
                          ("excl. stabilizer sites", ~f["flag_stabilizer_site"].to_numpy()),
                          ("excl. ratio>1", ~f["flag_ratio_gt1"].to_numpy())):
            m = evaluate_score(s["differential_ctx"].to_numpy()[keep], f["label"][keep], f["positive"][keep],
                               f["position"][keep], a.top_frac, a.n_boot, a.seed)
            sens.append({"init": init, "subset": tag, **{k: m[k] for k in ("n", "spearman", "spearman_lo", "spearman_hi", "auroc")}})
    pd.DataFrame(sens).to_csv(os.path.join(a.out, "sensitivity.csv"), index=False)

    # interface diagnostic
    strat, eff = [], []
    for init, s in scores.items():
        d = pd.concat([f.reset_index(drop=True), s], axis=1)
        r = D.stratified_report(d, ["differential_ctx", "differential_alone"], n_boot=a.n_boot, seed=a.seed)
        strat.append(r.assign(init=init))
        eff.append(D.context_effect_by_stratum(d).assign(init=init))
    pd.concat(strat).to_csv(os.path.join(a.out, "stratified_spearman.csv"), index=False)
    pd.concat(eff).to_csv(os.path.join(a.out, "context_effect.csv"), index=False)
    json.dump({"args": vars(a), "interface_cutoff": a.cutoff}, open(os.path.join(a.out, "settings.json"), "w"), indent=2)

    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 48)
    show = met[["score", "n", "spearman", "spearman_lo", "spearman_hi", "pearson", "auroc", "auroc_lo", "auroc_hi",
                "precision_at_k", "enrichment", "fold_spearman_min", "fold_spearman_max"]]
    print("\n=== zero-shot metrics (position-clustered 95% CI) ===")
    print(show.round(3).to_string(index=False))
    print("\n=== sensitivity (differential, trimer ctx) ===")
    print(pd.DataFrame(sens).round(3).to_string(index=False))
    print("\n=== context effect on differential by stratum ===")
    print(pd.concat(eff).round(3).to_string(index=False))
    print("\n=== Spearman by stratum ===")
    print(pd.concat(strat).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
