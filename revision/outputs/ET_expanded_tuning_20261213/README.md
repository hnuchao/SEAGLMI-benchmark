# ET: expanded-tuning stress test (completed 2026-12-14)

**Question.** Are the near-chance strict-protocol scores of DeepLMI, SPGNN and HetGAT-LMI an artefact of their small locked tuning grid (6 learning-rate/weight-decay candidates)?

**Design (pre-registered before launch, see `PREREGISTRATION.md`).** Same code, features, fixed 1:2 training negatives, inner-validation selection with the locked tie rule and ID-only outer prediction as the locked run; grid = 20 candidates (lr x {0.1, 1/3, 1, 3, 10} of the default x weight decay {0, 1e-5, 1e-4, 1e-3}), which contains the locked six. Strict protocol, 4 settings (warm, blind-miRNA, blind-lncRNA, blind-both) x 5 folds x 3 methods = 60 units, run on one RTX 3060 (outer truth never copied to the GPU host; scoring done locally by `rev_scripts/exp_ET_evaluate_20261213.py`).

**Result (all 60 units complete, 0 failures).** Pre-registered rule (every method x setting: five-fold mean AUROC exceeds the locked mean by < 0.03 and stays < 0.60) is **met** -> verdict `SUPPORTS_MANUSCRIPT` (`ET_verdict.json`).

| quantity | value |
|---|---|
| max change in 1:1 AUROC (five-fold mean) | +0.016 (HetGAT-LMI blind-both 0.484 -> 0.500) |
| min change in 1:1 AUROC | -0.003 (SPGNN blind-both) |
| mean change over 12 cells | +0.002 |
| max |change| in 1:10 AUROC | 0.012 |
| max expanded-grid mean AUROC (1:1) | 0.541 (SPGNN warm) |
| max |change| in 1:1 AP | 0.013 |
| selected-candidate inner-val AUROC | 0.50-0.63; mean 0.53-0.56 per method |
| grid spread (max-min inner AUROC) per unit | 0.037 on average |
| correlation inner-val (selected) vs outer AUROC | 0.14 |

Interpretation: a larger grid raises inner-validation AUROC slightly (a non-zero weight decay is selected in 65-80 % of units) but this does not transfer to the outer strict test, so the low strict scores are not explained by tuning budget. Not covered: MPGK-LMI, TEC-LncMir, preMLI, NDALMA (fixed recipes; 626-3,623 s per fold), SLNPM (already a 60-candidate grid).

**Reproduction check.** DeepLMI warm fold 0, locked candidate (lr 1e-4, wd 1e-4): inner AUROC 0.55528 (3060) vs 0.55535 (locked), same selected epoch 189.

**Files.** `ET_summary.tsv` (method x setting x ratio means), `ET_metrics_by_fold.tsv` (per fold, ET vs locked AUROC/AP), `ET_selected_candidates_by_fold.tsv`, `ET_verdict.json`, `pulled/ET_predictions` (ID-level scores, receipts), `pulled/A_training_ET` (per-candidate `candidate.json`, `selected.json`; checkpoints/val tables excluded). Generation scripts: `rev_scripts/ET_20261213/` and `rev_scripts/exp_ET_evaluate_20261213.py`. Manuscript use: Supplementary Table S9 Panel B (`generate_revision_assets_20261126.py::build_et_panel`), Section 2.6 and Section 5.3 one sentence each, reply letter R1-M3 item 4.
