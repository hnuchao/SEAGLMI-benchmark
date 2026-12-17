# ET: expanded-tuning stress test for the graph baselines (written 2026-12-13, before any run)

**Question (reviewer-style):** do DeepLMI, SPGNN and HetGAT-LMI stay near chance under strict evaluation only because the locked 6-point (lr x weight-decay) grid was too small?

**Design (fixed before launch)**
- Methods: DeepLMI, SPGNN, HetGAT-LMI (v2 adapter). Same code, features, fixed 1:2 training negatives, inner-validation pool and outer queries as the locked run (`anchor_inputs`, `evaluation_queries`); only the grid changes.
- Grid: 20 candidates per method = lr x {0.1, 1/3, 1, 3, 10} (of the method default) x weight decay {0, 1e-5, 1e-4, 1e-3}. It contains all 6 locked candidates, so the locked selection is a special case.
- Selection: each outer unit selects on its own inner-validation AUROC only, with the locked tie rule. No outer label is read before all selections of a method are finished.
- Units: strict protocol, warm / blind-lncRNA / blind-miRNA / blind-both, 5 folds each (60 units). Hardware: RTX 3060 (the locked run used a different GPU; absolute numbers can differ slightly).
- Primary outcome: five-fold mean AUROC on outer test_1x (1:1); secondary: AP, and the five-fold mean at 1:10.
- Not covered (stated as a limitation): MPGK-LMI, TEC-LncMir, preMLI (runtime or TensorFlow dependency), SLNPM and NDALMA (closed-form or internal grid).

**Decision rule (fixed before launch)**
- *Supports the manuscript* if, for every method x setting, the expanded-grid mean AUROC exceeds the locked mean by less than 0.03 and stays below 0.60.
- *Does not support* if any method x setting exceeds the locked mean by 0.03 or more, or reaches 0.60.
- Supports -> add a supplementary table plus one sentence in Section 3.7 and the reply letter (R1-M3 / R3-M2).
- Does not support -> per the authors' instruction it is not added to the supplement; the result is still reported to the authors, who decide whether the Limitations wording ("retuned or differently adapted versions might score differently") must be tightened. It is not silently dropped from this folder.
