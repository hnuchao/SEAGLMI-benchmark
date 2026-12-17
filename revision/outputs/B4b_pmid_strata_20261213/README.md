# B4b: PMID-stratified, degree-matched evaluation (2026-12-13)

Adds the replication stratum (≥2 PMIDs vs single PMID; n = 191 vs 1,334) to the degree-matched evidence-strata analysis behind Supplementary Table S18 (Panel B) and Fig. 4c.

- Script: `../../rev_scripts/exp_B4b_pmid_degree_matched_20261213.py` (usage `<results_root> <ledger_tsv> <out_dir>`). Matching logic is copied from B4 (greedy nearest-log-degree 1:1 matching of strict test negatives within the stratum, rank-based AUROC).
- Inputs (read-only): locked predictions `results/locked_predictions/A/<method>/<setting>/seed0/fold*/test_1x.tsv` from the local copy of the server backup `repair_ABC1_complete_20261025T090434Z_e693cfffcf` (`Documents\Codex\2026-10-22\…\outputs\server_backup`), and `02_…/data_ledgers_20261026/retained_pair_source_ledger.tsv` (column `listed_pmids`).
- Validation: the shared-negative output reproduces Table S18 Panel A exactly.
- Outputs: `B4b_pmid_stratum_degree_diagnostic.tsv`, `B4b_pmid_stratum_deg_matched_by_fold.tsv`, `B4b_pmid_stratum_shared_neg_by_fold.tsv`, `B4b_pmid_stratum_deg_matched_summary.tsv`, `B4b_pmid_stratum_shared_neg_summary.tsv`.
- Not listed in `../manifest_sha256.json` (separate folder created after the manifest). SHA-256 of the files can be computed with `Get-FileHash`.
- Headline (warm, degree-matched, strict): ≥2 PMIDs: SEAGLMI 0.661 ± 0.099, SEAGLMI-GBDT 0.686 ± 0.088, seed rule 0.626 ± 0.059, DeepLMI 0.511, SPGNN 0.518, degree prior 0.507; single PMID: 0.664, 0.672, 0.632, 0.502, 0.507, 0.496.
