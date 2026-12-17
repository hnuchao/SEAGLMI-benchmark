# ET: expanded-tuning stress test (scripts, 2026-12-13)

- `et_build_stage.py`: assembles the staging tree (patched copies of the locked trainers/predictor, features, anchor inputs, ID-only queries; no outer truth) that was uploaded to `~/bib_et` on the RTX 3060.
- Patches to the locked code (copies only; originals untouched): absolute paths `/root/...` -> `/home/houchao/bib_et/...`; `train_graph_grid.py` and `train_torch_adapter_v2.py` read the grid from `ET_GRID.json` and write to `A_training_ET`; `predict_selected_v2.py` reads `A_training_ET` and writes `ET_predictions`. Frozen plan JSON and gate are byte-identical to the locked run. gensim and ViennaRNA are stubbed (all features come from the frozen caches).
- `ET_GRID.json`: 20 candidates per method (lr x {0.1, 1/3, 1, 3, 10} of the default, weight decay {0, 1e-5, 1e-4, 1e-3}); contains the 6 locked candidates.
- `run_et.py`: 60 units (3 methods x 4 strict settings x 5 folds), 4 parallel workers, train -> lock inner selection -> ID-only prediction.
- Evaluation: `../exp_ET_evaluate_20261213.py` (truth only on the Windows machine). Pre-registration: `../../rev_outputs/ET_expanded_tuning_20261213/PREREGISTRATION.md`.
- Reproduction check: DeepLMI warm fold 0, locked candidate (lr 1e-4, wd 1e-4): inner AUROC 0.55528 (3060) vs 0.55535 (locked), same selected epoch 189.
