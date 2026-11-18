"""Write results/part1_summary.md from the Part 1 CSVs.

Numbers come from the CSVs. The prose makes specific claims, so each is asserted
against the data first: if the results change, this fails instead of printing
text that no longer matches.
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.evaluation import evaluate_score, paired_bootstrap_diff
from confdpo.part1 import load_part1

ROWS = [
    "base ESM-IF1: pre-only", "base ESM-IF1: post-only", "base ESM-IF1: contrast (no ref. correction)",
    "ProteinDPO: pre-only", "ProteinDPO: contrast (no ref. correction)", "ref-corrected contrast (DPO - base)",
    "base ESM-IF1: contrast, matched coverage", "structure-blind ESM-IF1 (coords masked), base",
    "BLOSUM62", "delta hydropathy", "delta volume", "delta charge",
    "simple features (ridge, out-of-fold)", "mutant residue mean (out-of-fold)",
    "ridge: simple + base pre-only", "ridge: simple + base pre + post",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", default="results/phase1")
    ap.add_argument("--part1", default="results/part1")
    ap.add_argument("--out", default="results/part1_summary.md")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--labels", default="inputs/Mut_ratio.csv")
    a = ap.parse_args()

    f, S, raw = load_part1(a.phase1, a.part1); S.pop("_components")
    y, pos, g = f["label"].to_numpy(), f["positive"].to_numpy(bool), f["position"].to_numpy()
    base = pd.read_csv(os.path.join(a.part1, "baselines.csv")).set_index("score")
    pr = pd.read_csv(os.path.join(a.part1, "paired.csv")).set_index("comparison")
    ct = pd.read_csv(os.path.join(a.part1, "controls.csv"))
    partial_path = os.path.join(a.part1, "partial_mota.csv")

    def orient(n):
        x = S[n][1]
        if n in raw and evaluate_score(x, y, pos, g, 0.1, 0, 0)["spearman"] < 0:
            return -x
        return x
    ref = "base ESM-IF1: pre-only"
    assert (len(f), f["position"].nunique(), int(pos.sum())) == (769, 181, 160), "counts quoted in the text are stale"

    ci = lambda v, lo, hi: f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    lines = ["| Score | Spearman [95% CI] | AUROC [95% CI] | Spearman vs base pre-only (paired CI) |", "|---|---|---|---|"]
    for n in ROWS:
        b = base.loc[n]
        if n == ref:
            d = "reference"
        else:
            r = paired_bootstrap_diff(orient(n), orient(ref), y, pos, g, "spearman", a.n_boot, 0)
            d = f"{r['diff']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]" + (" *" if r["excludes_zero"] else "")
        lines.append(f"| {n} | {ci(b.spearman, b.spearman_lo, b.spearman_hi)} | "
                     f"{b.auroc:.2f} [{b.auroc_lo:.2f}, {b.auroc_hi:.2f}] | {d} |")
    lines.append("| unconditioned PLM (ESM-2) | not run | not run | not run (no weights available locally) |")
    table = "\n".join(lines)

    P = lambda k: pr.loc[k]
    d = lambda k, s: f"{P(k)[s + '_diff']:+.3f} [{P(k)[s + '_lo']:+.3f}, {P(k)[s + '_hi']:+.3f}]"
    sup = lambda k, s: bool(P(k)[s + "_supported"])
    K = {"cvp": "base contrast vs base pre-only", "dcvp": "DPO contrast vs DPO pre-only",
         "rcvp": "ref-corrected contrast vs ref-corrected pre-only", "dvb": "DPO contrast vs base contrast",
         "dpvbp": "DPO pre-only vs base pre-only", "cvs": "base contrast vs simple features ridge",
         "pvs": "base pre-only vs simple features ridge", "pvb": "base pre-only vs BLOSUM62 (oriented)",
         "pvm": "base pre-only vs mutant residue mean", "pvblind": "base pre-only vs structure-blind (base)",
         "spre": "simple + base pre vs simple (does structure score add?)",
         "post_b": "simple + base pre + post vs simple + base pre (does post add?)",
         "post_d": "simple + DPO pre + post vs simple + DPO pre (does post add?)",
         "mc_b": "matched-coverage contrast vs standard contrast (base)"}
    # --- claims made in the prose, checked against the data
    assert not sup(K["cvp"], "spearman") and P(K["cvp"])["auroc_hi"] < 0.0 + 1e-9, "contrast vs pre-only claim"
    assert P(K["dcvp"])["auroc_hi"] < 0 and P(K["rcvp"])["spearman_hi"] < 0
    assert not sup(K["cvs"], "spearman") and not sup(K["cvs"], "auroc")
    assert sup(K["post_b"], "spearman") and not sup(K["post_b"], "auroc") and not sup(K["post_d"], "spearman")
    assert not sup(K["dpvbp"], "spearman") and P(K["dvb"])["auroc_hi"] < 0
    assert sup(K["pvb"], "spearman") and sup(K["pvm"], "spearman") and not sup(K["pvs"], "spearman") and sup(K["pvs"], "auroc")
    assert sup(K["pvblind"], "spearman") and sup(K["spre"], "spearman")
    assert P(K["mc_b"])["spearman_hi"] < 0

    C = ct.set_index(["score", "null"])
    cases_ = list(dict.fromkeys(ct["score"]))
    sw = lambda s: C.loc[(s, "swap pre/post per variant")]
    sh = lambda s: C.loc[(s, "shuffle post across variants")]
    for s in cases_:
        assert sw(s).p_spearman < 0.01 and sw(s).p_auroc < 0.05, s
    assert sh("base ESM-IF1 contrast").p_upper_spearman < 0.01 and sh("base ESM-IF1 contrast").p_upper_auroc > 0.05
    assert sh("ProteinDPO contrast").p_upper_spearman > 0.05
    assert sh("ref-corrected contrast (DPO - base)").obs_spearman < sh("ref-corrected contrast (DPO - base)").null_spearman_lo

    pp_path = os.path.join(a.part1, "partial_paired.csv")
    if not os.path.exists(partial_path) or not os.path.exists(pp_path):
        partial = ("Not run. No motavizumab signal table was available (`python scripts/part1_controls.py --mota-csv FILE "
                   "--mota-col COLUMN` will run it). Nothing was estimated or assumed.")
    else:
        pa = pd.read_csv(partial_path).set_index("score")
        pp = pd.read_csv(pp_path).set_index("a")
        Q = lambda n: pa.loc[n]
        pc = lambda n: f"{Q(n).partial:+.2f} [{Q(n).partial_lo:+.2f}, {Q(n).partial_hi:+.2f}]"
        pd_ = lambda n: f"{pp.loc[n]['diff']:+.2f} [{pp.loc[n]['lo']:+.2f}, {pp.loc[n]['hi']:+.2f}]"
        kb, kd, km, kr = ("base ESM-IF1: contrast (no ref. correction)", "ProteinDPO: contrast (no ref. correction)",
                          "base ESM-IF1: contrast, matched coverage", "ref-corrected contrast (DPO - base)")
        assert pp.loc[kb].excludes_zero and pp.loc[kb]["diff"] > 0 and pp.loc[km].excludes_zero and pp.loc[km]["diff"] > 0
        assert not pp.loc[kd].excludes_zero and not pp.loc[kr].excludes_zero
        assert Q("base ESM-IF1: pre-only").corr_with_mota > 0.5 and Q(kb).corr_with_mota < 0.4
        partial = f"""the pre-only score tracks the motavizumab signal (Spearman
  {Q('base ESM-IF1: pre-only').corr_with_mota:.2f} base, {Q('ProteinDPO: pre-only').corr_with_mota:.2f} ProteinDPO); the contrast tracks it much less ({Q(kb).corr_with_mota:.2f}, {Q(kd).corr_with_mota:.2f}).
  Partial Spearman with the ratio after controlling for the motavizumab signal: base pre-only {pc('base ESM-IF1: pre-only')}, base contrast {pc(kb)};
  ProteinDPO pre-only {pc('ProteinDPO: pre-only')}, ProteinDPO contrast {pc(kd)}.

  | Partial Spearman, contrast minus pre-only (paired CI) | Difference | Supported |
  |---|---|---|
  | base ESM-IF1 | {pd_(kb)} | {'yes' if pp.loc[kb].excludes_zero else 'no'} |
  | base ESM-IF1, matched coverage | {pd_(km)} | {'yes' if pp.loc[km].excludes_zero else 'no'} |
  | ProteinDPO | {pd_(kd)} | {'yes' if pp.loc[kd].excludes_zero else 'no'} |
  | reference-corrected (DPO - base) | {pd_(kr)} | {'yes' if pp.loc[kr].excludes_zero else 'no'} |

  Reading: for base ESM-IF1 the contrast carries more signal than pre-only once the motavizumab signal is removed, and the paired interval
  excludes 0 (also under matched coverage). It does not for ProteinDPO or the reference-corrected score. Raw Spearman is unchanged, so this
  says the contrast's signal is less tied to general tolerance, not that it predicts better. Lower bounds are near 0, this is one of about
  30 intervals with no multiplicity correction, and the motavizumab signal is only a proxy for stability (it binds both conformations, and
  it is the denominator of the ratio, so the two are linked by construction, which partial correlation can over-correct)."""
    lab = pd.read_csv(a.labels, encoding="utf-8-sig").dropna(subset=["Median_1_AM14", "Median_2_AM14"])
    r1, r2 = lab.Median_1_AM14 / lab.Median_1_MOTA, lab.Median_2_AM14 / lab.Median_2_MOTA
    from scipy.stats import spearmanr as _sp
    rep_all, rep_hi = _sp(r1, r2).statistic, _sp(r1[lab.mean_AM14 >= 200], r2[lab.mean_AM14 >= 200]).statistic
    lowfrac = float((lab.mean_AM14 < 200).mean())
    b_ = lambda n: base.loc[n]
    md = f"""# Part 1 summary

RSV F, 769 single substitutions at 181 positions, scored on 4MMT (prefusion) and 3RRR (postfusion) trimers.
Position-held-out folds (5), 95% intervals from resampling whole positions. AUROC calls ratio > 0.5 pre-favouring
(160 of 769 variants). `*` = the paired interval for the difference excludes 0. Higher score = more pre-favouring.
Single-feature baselines are oriented so their own correlation is positive (this favours the baseline).

{table}

## Does the contrast add anything beyond pre-only and the baselines?

**No, not in any way these data support.**

- **The contrast is not better than pre-only.** Base ESM-IF1: Spearman difference {d(K['cvp'], 'spearman')}, AUROC difference
  {d(K['cvp'], 'auroc')} (the contrast is worse in AUROC). ProteinDPO: Spearman {d(K['dcvp'], 'spearman')}, AUROC
  {d(K['dcvp'], 'auroc')}. With reference correction the contrast is worse than the reference-corrected pre-only score on both
  metrics (Spearman {d(K['rcvp'], 'spearman')}, AUROC {d(K['rcvp'], 'auroc')}).
- **The contrast does not clearly beat simple substitution features.** Against a ridge on hydropathy, volume, charge and BLOSUM62:
  Spearman {d(K['cvs'], 'spearman')}, AUROC {d(K['cvs'], 'auroc')}.
- **ProteinDPO is not better than base ESM-IF1.** Pre-only: Spearman {d(K['dpvbp'], 'spearman')}. Contrast: AUROC
  {d(K['dvb'], 'auroc')} (worse). The reference-corrected contrast (the part DPO changed) is the weakest score in the table
  (Spearman {b_('ref-corrected contrast (DPO - base)').spearman:.2f}, AUROC {b_('ref-corrected contrast (DPO - base)').auroc:.2f}).
- **One weak positive, treat as suggestive.** Adding the post score to a ridge that already has pre-only and the simple features
  raises Spearman by {d(K['post_b'], 'spearman')} for base ESM-IF1, but not AUROC ({d(K['post_b'], 'auroc')}), and not for ProteinDPO
  scores ({d(K['post_d'], 'spearman')}). Roughly 30 intervals were examined with no multiplicity correction, and this one's lower
  bound is close to 0.

## What the controls say

- **Swap null** (randomly relabel which backbone is pre or post, per variant): every contrast beats it on both metrics (largest two-sided p = {max(max(sw(s).p_spearman, sw(s).p_auroc) for s in cases_):.4f}),
  so the orientation of pre - post matters and the signal is not an artefact of the contrast's magnitude. This alone does not show
  the post score helps, because pre-only already carries the signal.
- **Post-shuffle null** (keep each variant's pre score, pair it with another variant's post score): base ESM-IF1's contrast
  beats it in Spearman ({sh('base ESM-IF1 contrast').obs_spearman:.3f} vs null mean {sh('base ESM-IF1 contrast').null_spearman_mean:.3f},
  one-sided p = {sh('base ESM-IF1 contrast').p_upper_spearman:.4f}) but not in AUROC ({sh('base ESM-IF1 contrast').obs_auroc:.3f} vs
  {sh('base ESM-IF1 contrast').null_auroc_mean:.3f}, p = {sh('base ESM-IF1 contrast').p_upper_auroc:.2f}). It does not for ProteinDPO
  (p = {sh('ProteinDPO contrast').p_upper_spearman:.2f}), and the reference-corrected contrast is *worse* than with a shuffled post score.
  Caution: a shuffled post score adds independent noise, and the real post score is correlated with pre (both reflect general
  tolerance of a substitution), so beating the shuffle partly reflects cancelling that shared component. It is not by itself
  evidence of conformation-specific information; the direct comparison with pre-only above is.
- **The backbone matters.** Base pre-only beats ESM-IF1 with every coordinate masked by a paired Spearman difference of
  {d(K['pvblind'], 'spearman')}; the structure-blind score is at chance (Spearman {b_('structure-blind ESM-IF1 (coords masked), base').spearman:.2f}).
  This is a crude stand-in, not a true protein language model.
- **Pre-only beats the simple baselines, with caveats.** Against BLOSUM62 Spearman {d(K['pvb'], 'spearman')} and the mutant-residue mean
  {d(K['pvm'], 'spearman')}; against the simple-feature ridge the Spearman difference is {d(K['pvs'], 'spearman')} (not supported) while
  AUROC is {d(K['pvs'], 'auroc')}. A structure score does add on top of the simple features (Spearman {d(K['spre'], 'spearman')}).
- **Unequal conditioning inflated the contrast.** Residues resolved in only one structure were visible to one pass. Masking them in both
  lowers the base contrast by {d(K['mc_b'], 'spearman')} Spearman. The primary definition was fixed beforehand and not changed.
- **Partial correlation controlling for motavizumab signal (stability confound):** {partial}

## Limits

Label reliability: the two replicate medians agree at Spearman {rep_all:.2f} on their ratios ({rep_hi:.2f} among variants with AM14 >= 200); {lowfrac:.0%} of variants have AM14 below 200. One fold assignment and one seed.
The unconditioned PLM baseline was not run (no weights available locally). Intervals are position-clustered but not corrected for
multiple comparisons. Nothing here involves DPO training.
"""
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
