# Audit of the pre/post contrast and splits

Run with `python scripts/audit.py` (needs the weights and `results/phase1/clean.csv`). All checks passed on 2026-11-17 data.

## What was checked

| Check | Result |
|---|---|
| Backbone completeness: no non-finite N/CA/C in either structure | 0 incomplete residues (1350 pre, 1280 post) |
| Alignment by author number: identity over residues shared by pre and post | 426/430 identical (99.1%) |
| The four differences are exactly the declared engineered DS-Cav1 sites | 155, 190, 207, 290 |
| WT residue in the CSV matches the structures at every kept position | yes |
| Scoring mask = residues with complete backbone in every protomer of both structures, recomputed by parsing the raw PDB text | 422 = 422, no difference |
| Every kept variant's mutated position is inside the mask | yes |
| Pipeline log-likelihood equals a manual sum over exactly the mask positions | max difference 1.8e-4 |
| Sum over the mask differs from the whole-grid sum (the mask is active) | up to 680 log units |
| Each residue position lies in exactly one fold | 181 positions, 0 split |
| Positions with several substitutions stay together | 180 positions, up to 5 variants each, one fold each |
| One row per variant (replicates collapsed) | 769 rows, 769 unique |

## How the contrast is defined

Log-likelihoods are summed over the mask only. The decoder is still teacher-forced on the full sequence, and the encoder sees every residue resolved in the structure, so residues outside the mask influence the score as context but do not enter the sum.

## Problems found

1. **Fixed.** `ConformationDPOTrainer.fit` checked sequence overlap between train and validation but not position overlap, so it would have accepted two different substitutions at one position on opposite sides of a split. It now calls `assert_position_disjoint` and refuses. The check also handles multi-mutants and warns if the frames have no position column.
2. **Quantified, definition unchanged.** The two conformations are not conditioned on identical information: 17 residues are resolved in prefusion only, so the prefusion pass sees their coordinates and the postfusion pass does not. They are excluded from the sum but can still shift neighbouring residue scores. Masking those residues in both structures ("matched coverage", `scripts/part1_extra_scores.py`) lowers the contrast: base ESM-IF1 Spearman 0.314 to 0.272 (paired difference -0.042, 95% CI -0.086 to -0.003) and ProteinDPO 0.270 to 0.216 (-0.054, CI -0.089 to -0.023). So the unequal conditioning inflated the contrast by roughly 0.04-0.05 Spearman. The primary definition was fixed before this was measured and was not changed afterwards; matched-coverage numbers are reported alongside it.

## Not applicable

All variants are single substitutions, so no variant spans two positions; the multi-mutant grouping is implemented and tested but unused.
