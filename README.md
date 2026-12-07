# DRAV-15: Decision-Relevant Adaptive Verification

Companion materials for *Decision-Relevant Adaptive Verification of Uncertain Urban Service Records for Facility Siting: A Reproducible Geospatial Simulation Study*.

**Version 1.0.0 — research code and deposited simulation-output package.** The original full confirmatory, geographic-transfer and sensitivity results, frozen source modules and both experimental protocols are included. The exact geographic input archive has been recovered and verified privately but is not distributed pending licensing review. The full simulation has not been independently rerun; strict spot replay did not reproduce every inspection sequence. The synthetic POI labels are not empirical ground truth.

## 1. Quick verification (no geographic input needed)

From the repository root, using a clean Python environment:

```sh
python -m pip install -r requirements.txt
python validation/audit_confirmatory.py
python validation/audit_release.py
python figures/regenerate_numeric_figures.py
```

The confirmatory audit reads the byte-preserved evidence ZIP directly (no extraction needed) and writes new reports to `reruns/confirmatory_audit/`. The transfer audit checks flat tables and all 12,816 sealed checkpoints. Both are output reanalysis, not new simulation. The requirements are the verified audit environment, not a recovered original Colab lockfile. Numeric plots reproduce the underlying data of Figures 4–8, not necessarily their exact published layout; Figures 1–3 are retained diagrams.

To check the package integrity on Linux/macOS: `sha256sum -c SHA256SUMS.txt`.

## 2. Archive contents

- `src/`: original scientific modules, both original frozen protocols, original tests and evidence verifiers. Source and protocol fingerprints match the original run configurations.
- `results/confirmatory_full/`: original FULL ZIP with 60,480 outcome rows, 302,400 action rows, 2,160 checkpoint triplets, summary tables and original source snapshot. The flat `run_config.json`, `run_summary.json` and `checksum_manifest.json` are exact copies from the archive; the original manifest applies to members of that archive, not the enclosing directory.
- `results/transfer_full/`: original flat outputs/configuration/manifest plus compressed original checkpoints (12,816 records). Includes independent heldout and exploratory sensitivity data.
- `results/`: compact manuscript summary tables.
- `validation/`: portable deposited-output audits, prior audit records, source fingerprint check, strict replay report and current audit evidence. The portable confirmatory audit preserves the supplied audit logic, changing only argument/path handling and failure exit status.
- `configs/`: manuscript-transcribed design notes; original execution configurations are in the respective results directories.
- `data/`: provenance and recovered input summary only; the original geographic ZIP is excluded.
- `figures/`: manuscript figures and numeric regeneration script.
- `notebooks/`: optional audit and recovery notebooks; the recovery notebook is historical and cannot guarantee the same input snapshot if rerun.

## 3. Simulation with the exact frozen input (local only until data distribution is authorized)

Required original archive: `DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip`, SHA-256:

```
00f3409263e3b70773d32fcf8a610071f383d2cbf98bacd779c6b7cb269aa9db
```

Do not use the incomplete initial archive or download fresh layers as a substitute. Check the exact digest before running. For example:

```sh
python validation/prepare_private_tests.py /path/to/frozen.zip
python -m pytest -q src/test_b2r.py src/test_wp2c.py
python validation/replay_frozen_input.py /path/to/frozen.zip
python src/drav_b2.py --wp1 /path/to/frozen.zip --out reruns/confirmatory
python src/wp2c_engine.py --wp1 /path/to/frozen.zip --out reruns/transfer --mode FULL --phase ALL
```

The first command checks the archive digest and extracts the required private geographic fixtures into the ignored `src/scratch_inputs/` folder. The original WP2-C checksum test has a fixed historical path; the explicit preparatory check is authoritative for a differently named/local ZIP. The strict spot replay currently returns nonzero because of the known discrepancies; the simulation commands remain available for controlled investigation. Use a fresh output directory for a new run. The original scientific modules and protocols have not been changed. Do not overwrite frozen evidence with new outputs. Full campaigns were not executed in the release audit.

## 4. Audit findings and limitations

The current reanalysis recovered the confirmatory primary effect from raw outcome records (23.0046% reduction in mean regret), the geographic transfer effect (28.3468%), and positive mean paired effects for all 11 exploratory sensitivity variants. All 29 original confirmatory checks passed again; 18 original unit tests passed with private input fixtures supplied. See `validation/` for evidence. The v1.4 replay of three selected holdout cells matched six regret, actual-loss and oracle-loss values within 1e-12, but inspection sequence digests and posterior loss differed in Samarkand and Nukus. The cause is not established. Neither the output reanalysis nor the spot replay certifies full independent simulation reproducibility or field validity.

## 5. Publication and data rights

See `docs/DATA_SOURCES_AND_LICENSES.md` and `docs/REPRODUCIBILITY_NOTES.md`. The public deposit is limited to research code, protocols, simulation outputs, figures and audit materials; it does not include the exact frozen geographic input archive. Requests for the frozen input archive may be directed to the corresponding author (e.reypnazarov@tuit.uz), subject to applicable source licensing and authorization. A fresh download of the geographic sources is not guaranteed to reproduce the frozen snapshot. No general software reuse license is asserted by this package; third-party rights remain applicable.
