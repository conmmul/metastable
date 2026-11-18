# metastable

Predicting how single mutations shift a viral fusion protein between its prefusion and postfusion conformations, using structure-conditioned protein models.

Current target: RSV F. Prefusion structure 4MMT, postfusion structure 3RRR, with a per-variant ratio of AM14 (prefusion-specific) to motavizumab (pre and post) binding as the label.

## Idea

[ProteinDPO](https://github.com/evo-design/protein-dpo) is built on ESM-IF1, which scores a sequence given a backbone structure. Here, the same model scores each variant against both trimeric backbones, and the difference in likelihood is used as a conformational preference score:

```
S(y) = beta * [ log p(y | pre) - log p(y | post) ]   (relative to a reference model)
```

The plan is to evaluate this zero-shot, then fine-tune with DPO-style losses on the measured ratios.

## Status

- Data loading and validation against both structures: done
- Zero-shot scoring and position-held-out evaluation: done
- DPO trainer (paired and weighted losses, pre-only ablation): implemented and unit tested, not yet run on real data
- Cross-validated training experiments: not started

Early zero-shot results are modest. The model gives some signal (Spearman about 0.3), mostly from the prefusion score alone, and the pre/post contrast has not yet added to it.

## Layout

```
src/confdpo/   structure.py, data.py, dataset.py   loading and validation
               scoring.py, losses.py, trainer.py   model scoring and DPO training
               evaluation.py, diagnostics.py       metrics and interface diagnostic
scripts/       phase1_zero_shot.py and other entry points
configs/       dataset and training configs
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
