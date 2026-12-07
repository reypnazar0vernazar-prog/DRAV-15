# DRAV-15 | WP2-B2-R FULL Confirmatory Independent Audit v1.3

Input: `DRAV15_WP2_B2_R_EVIDENCE_v1_2_FULL.zip` supplied by user on 2026-11-12.

The report and derived CSV tables were independently calculated from the 60,480 archived outcome rows, 302,400 action rows, 2,160 block metadata/checkpoint triplets, code/protocol snapshots and 16 manifest SHA-256 values. All 29 gates passed. The original simulator was not rerun from WP1 geodata.

- `WP2_B2_R_FULL_Independent_Confirmatory_Audit_v1_3.docx`: concise professional report.
- `WP2_B2_R_FULL_Independent_Confirmatory_Audit_v1_3.md`: detailed technical report.
- `integrity_checks.csv`: 29 machine-checked gates.
- `independent_seed_level_primary.csv`: 30 independent MC-seed paired effects.
- `independent_primary_by_{city,minutes,profile,scenario}.csv`: descriptive stratified contrasts.
- `independent_methods_budget10.csv`: method averages for the frozen primary budget.
- `independent_budget_metrics.csv`: budget-response table.
- `independent_audit_summary.json`: machine-readable results.
- `budget10_mean_regret.png`: figure for the report.
- `audit_full.py`: independent integrity and stats audit script (currently points to original evidence path in `/mnt/data`; edit `ZIP` if running elsewhere).

Scientific result is CONDITIONAL on fixed three urban AOIs, artificial POI validity/error models and hypothetical candidate sites. Real-world POI accuracy and external-city validity remain unproven.

For a portable version with the same audit logic, run `python validation/audit_confirmatory.py`. The original script is retained for provenance.
