# metastable

Predicting how single mutations shift a viral fusion protein between its prefusion and postfusion conformations, using structure-conditioned protein models.

Prefusion-specific and Pre/Post-fusion specific antibodies tell us the fraction of fluorescent signal that is prefusion. 
```
% prefusion = prefusion-specific signal / pre and post specific signal (total)
```
## Idea & Motivation
I read the [ProteinDPO](https://github.com/evo-design/protein-dpo) when it came out following a conversation with my PI about a lot of the concepts they proposed here. Specifically, we were wondering whether pre/post measurements could guide a protein language model toward sequences that better meet that particular design goal.
Thus, I have been trying to adopt this architecture and fine-tune with some data we have on hand.
I didn't have super high hopes going into this since there is limited data, but proof of concept was interesting to try out.

ProteinDPO is built on ESM-IF1, which scores a sequence given a backbone structure. Here, the same model scores each variant against both trimeric backbones, and the difference in likelihood is used as a conformational preference score:

```
S(y) = beta * [ log p(y | pre) - log p(y | post) ]   (relative to a reference model)
```

The plan is to evaluate this zero-shot, then fine-tune with DPO-style losses on the measured ratios.

## Status

- Data loading and validation against both structures: done
- Zero-shot scoring and position-held-out evaluation: done
- Audit, baselines and controls (`docs/audit.md`): done
- Supervised models on frozen features: done
- DPO trainer (paired and weighted losses, pre-only ablation): implemented and unit tested, not yet run on real data
- Cross-validated DPO experiments: not started; held until a pilot shows it is worth the GPU time

## Results so far

769 single substitutions at 181 positions, position-held-out CV, 95% intervals from resampling positions. No DPO training has been run.

- Zero-shot signal is modest. Base ESM-IF1 prefusion-only scores Spearman 0.32 [0.23, 0.40], AUROC 0.76. The pre/post contrast scores 0.31 and is not better than prefusion-only.
- ProteinDPO weights are not better than base ESM-IF1, and the reference-corrected contrast is the weakest score (Spearman 0.12).
- The prefusion-only score tracks the motavizumab signal (0.60). After controlling for it, the base contrast keeps more signal than prefusion-only (partial Spearman 0.21 vs 0.11, paired difference +0.10 [+0.02, +0.18]). This does not hold for ProteinDPO and is one of about 30 unadjusted comparisons, so it is suggestive only.
- Supervised ridge or boosting on frozen features (zero-shot scores, per-site log-probabilities, substitution and geometry features) did not beat a ridge on simple features plus the base scores (Spearman about 0.35).
- Replicate medians agree at Spearman 0.94, so label noise is not the limit.

Full tables: `results/part1_summary.md` (regenerate with `scripts/part1_summary.py`; `results/` is not tracked).

## Layout

```
src/confdpo/   structure.py, data.py, dataset.py   loading and validation
               scoring.py, losses.py, trainer.py   model scoring and DPO training
               evaluation.py, diagnostics.py       metrics and interface diagnostic
               features.py, geometry.py, frozen.py  baselines and frozen-feature models
scripts/       phase1_zero_shot.py, part1_*.py and other entry points
configs/       dataset and training configs
docs/          audit.md
tests/         pytest suite
inputs/        variant table and PDBs (not tracked)
```

## Setup

Requires the ESM-IF1 and ProteinDPO weights (Zenodo 10.5281/zenodo.11218181), a CUDA GPU, and the environment from `scripts/build_env.sh` then `scripts/repair_env.sh`. `fairseq` is not needed.

```
python -m pytest tests/
python scripts/phase1_zero_shot.py
```

## Notes

- The model sees backbone coordinates only, so glycans and antibody epitope effects are invisible to it.
- The upstream ProteinDPO repository has no training code; the trainer here is a reimplementation from the paper.
