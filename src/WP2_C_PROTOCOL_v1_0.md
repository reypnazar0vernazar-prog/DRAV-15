# DRAV-15 — WP2-C Robustness, Sensitivity and Cross-City Generalization Protocol v1.0

**Status:** FROZEN BEFORE WP2-C PILOT/FULL evaluation (12 November 2026).  
**Research stream:** GeoAI-supported, decision-relevant active POI verification for equitable 15-minute city planning.  
**Inputs:** `DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip` (SHA-256 `00f3409263e3b70773d32fcf8a610071f383d2cbf98bacd779c6b7cb269aa9db`) and read-only previous WP2-B2-R confirmatory evidence.  
**Code lineage:** unmodified `wp2a_core.py` + unmodified `drav_b2.py` from WP2-B2-R v1.2; new `wp2c_engine.py` for policy-parameter perturbation and independent holdout evaluation.

## 1. Scientific question and scope

WP2-B2-R FULL found a lower synthetic decision regret for Adaptive DRAV compared with Static DRAV at a 10-record audit budget under a fixed, assumed posterior. WP2-C asks whether that effect is **fragile** to posterior misspecification, spatial dependence, the decision search space and the restriction to one set of city AOIs.

**RQ1 — Robustness:** Does the paired Static-minus-Adaptive regret remain positive when the verification posterior assumptions and shortlist size change, while the synthetic truth is held constant?

**RQ2 — Model sensitivity:** Which perturbations (source-validity prior, outage probability, spatial grouping, EVSI shortlist size, site coreset) materially change the direction or magnitude of the effect?

**RQ3 — Cross-city transfer of configuration:** If the verification-policy hyperparameters are selected from **two** real-geography AOIs, how does the resulting policy perform on the **third held-out AOI without retuning**, compared with an unmodified default policy and a static-policy control?

This is **not** transfer of a trained neural GeoAI model: no fitted neural model or observed POI truth labels exist. It is transfer of **verification policy configuration**. Three fixed 2.5-km AOIs (Tashkent, Samarkand, Nukus) cannot support statistical claims about other cities in Uzbekistan.

## 2. Data, intervention and frozen definitions

- **City AOIs:** WP1 fixed circles of radius 2.5 km centered in Tashkent, Samarkand and Nukus; 4.1-km surrounding data halo. Walking paths from OSM; candidate POIs from OSM and Overture; demand proxy from GHS-POP 2020.
- **Service:** grocery only. No inference about pharmacies, schools, opening hours or service capacity.
- **Walking travel speeds:** 1.2 m/s with network shortest paths; assessment thresholds: 5, 8, 10 min. Within one `city × profile × scenario × seed`, synthetic validity, coordinate perturbation, and selected set of eligible POIs are unchanged across thresholds.
- **Decision:** exactly two hypothetical new sites from a deterministic spatially spread coreset; original reference set has up to 80 nodes. No land-ownership, zoning, physical buildability, cost or capacity constraints.
- **Posterior:** grouped outage + Bernoulli valid-POI mixture; source-class validity reference values 0.96, 0.83, 0.72 and grouped outage prior 0.08 are modeling assumptions, not field-calibrated probabilities.
- **Oracle and regret:** exact best two-site placement within each *same* frozen coreset under the generated synthetic POI validity. Regret is the true loss of the policy decision minus the coreset-specific oracle loss. Compare policies only **within the same site coreset**.
- **Equity:** spatial quadrant weighting, not demographic equity. Candidate geometry and quadrants are fixed per problem and independent of posterior perturbations.
- **Budget:** 10 inspected records (primary). No reranking of cities after viewing holdout performance.
- **Truth generator:** import unchanged WP2-B2-R `frozen_truth_fixture`, which derives validity and geolocation perturbations from city/profile/scenario/seed only; group 800 m for the actual synthetic generator. The **assumed** posterior group size may vary without changing truth. Four fixed synthetic scenarios: `model_consistent`, `spatial_heavy`, `source_miscalibrated`, `label_geo_stress`. The last one uses an approximate Euclidean correction to graph distance and is not a rerouted GIS model.

## 3. Frozen WP2-B2-R evidence as descriptive anchor (C0)

The v1.2 FULL campaign and its 30 independent Monte Carlo seeds 20270101–20270130 remain **unaltered and never used to select WP2-C hyperparameters**. They are used only for source verification and an interaction table across city, scenario, minute threshold, inventory and budget. Previously preregistered WP2-B2-R test is not re-labeled as a new independent confirmation.

## 4. One-factor-at-a-time sensitivity panel (C1)

Baseline `Variant = (EVSI shortlist 12, assumed outage 0.08, source logit shift 0, assumed group grid 800 m, candidate coreset 80 sites)`.

| Parameter | Frozen values | Interpretation |
|---|---|---|
| EVSI shortlist | 4, **12**, 24 | Heuristic screening / compute–quality tradeoff |
| Assumed grouped-outage probability | 0.04, **0.08**, 0.16 | Posterior miscalibration; **truth unchanged** |
| Assumed source-prior logit shift | −0.6, **0**, +0.6 | Posterior under-/overconfidence; **truth unchanged** |
| Assumed spatial group grid | 400, **800**, 1200 m | Inference-model spatial dependence; **truth fixed to original 800 m** |
| Two-site candidate coreset | 40, 60, **80** | Discrete optimization restriction and compute cost; **within-coreset contrasts only** |

Exactly eleven configurations (reference plus ten one-factor perturbations). Evaluate Adaptive DRAV and Static DRAV with the **same posterior variant, synthetic truth, budget and candidate sites** for each matched cell. Random seeds for sensitivity `20290101…20290106` are disjoint from the earlier confirmatory, training and holdout seeds. Outcomes are **exploratory**; the matrix is not a new preregistered confirmatory hypothesis test. Runtime is measured per policy and flagged as descriptive wall time, not hardware-neutral algorithmic complexity.

## 5. Zero-shot configuration transfer: leave-one-city-out (C2)

For each held-out AOI `h` in `{Tashkent, Samarkand, Nukus}`:

1. **Training only on other two AOIs.** Search nine configurations: EVSI shortlist `{4,12,24}` × outage prior `{0.04,0.08,0.16}`. Minimize **mean Adaptive DRAV regret** on training-city synthetic data. Deterministic tie breaking favors proximity to the frozen reference (12, 0.08), then lower cap and lower q0.
2. **Training seeds:** `20281101…20281106`, not used in WP2-B2-R FULL and not used in cross-city TEST. Both inventory profiles and all four scenarios, only **8-minute** threshold for tuning.
3. Freeze and SHA-protect `selected_hyperparameters.json` **before running any holdout evaluation**. If the selected file/config is incomplete, **fail closed** rather than silently re-tuning on test results.
4. **Holdout test:** `20281201…20281230`, exactly 30 fresh Monte Carlo seeds. Evaluate **5, 8, 10 min**, two profiles, all four scenarios on held-out `h` without seeing any held-out truth for model selection.
5. Four pre-specified evaluation arms (matched synthetic truth): `selected_adaptive`, `selected_static` (same selected config), `reference_adaptive` and `reference_static` (unmodified 12, 0.08). Each arm uses a **80-site** candidate coreset, 10 verifications and identical setting of all other components.

**Primary transfer descriptive outcome:** `selected_static regret − selected_adaptive regret`, averaged by **Monte Carlo seed** across the three fixed AOIs and 24 held-out design cells per AOI. Secondary: `reference_adaptive regret − selected_adaptive regret` tests whether tuning generalizes better than the no-tuning reference; negative values explicitly indicate transfer harms performance. Report both; do **not** choose the primary outcome based on which is favorable.

Although a t interval and bootstrap can be calculated from the 30 repeated Monte Carlo seeds, it measures stochastic simulation error **conditional on three chosen AOIs and an assumed DGP**, not city-to-city sampling variation. Every held-out city is also reported separately. Under three folds, broad city-generalization claims are prohibited.

## 6. Required evaluation metrics

- Paired decision regret, mean, median, zero-regret fraction, policy ties/wins/losses.
- Grouped by held-out city, scenario, time threshold, synthetic inventory and seed.
- Paired `Static−Adaptive` and `Reference adaptive−Tuned adaptive` contrasts; 95% seed-level Student-t and percentile bootstrap CIs **only if n ≥ 3**, and seed-level sign-flip p used cautiously under exchangeability assumptions.
- Computational work: per-policy runtime, number of site candidates, EVSI cap, decision changes, and inspected record digests; note host dependence of timing.
- Site cardinality: always recompute coreset oracle; absolute regret from 40 vs 80 sites **is not directly comparable** because oracle feasible sets differ.
- Nondegenerate case percentage, frozen-truth hash pairing, seed overlap checks, no duplicate keys.

No significance claims for 11 exploratory sensitivity variants. If CIs across held-out cities are requested later, **at least more truly independent city AOIs** are needed; a bootstrap of 72 design cells is pseudo-replication.

## 7. Run modes and checkpoint design

- `SMOKE` — 1 train seed, 1 test seed, 1 profile × 1 scenario × 8 minutes, reduced tuner; no inferential claims.
- `PILOT` — 2 train seeds, 4 test seeds, one profile × two scenarios × 5/8/10 minutes; exploratory.
- `FULL` — frozen training 6 seeds, holdout 30 test seeds, sensitivity 6 seeds and full factorial. This design is computationally more expensive than SMOKE and uses Google Colab CPU; GPU not required.
- Output directory is **mode-specific**, includes SHA-256 of WP1 input and all algorithm/protocol modules and exact settings. Every evaluation is atomically checkpointed with a content digest and provenance. A mismatched or corrupt checkpoint fails closed. Google Drive is recommended to persist progress.
- `TUNE` must complete and freeze selections before `TEST`. `ALL` runs `TUNE → TEST → SENS`; rerunning resumes completed checkpoints. A separate `SENS` phase can be used after `TUNE`. 
- The notebook exports a ZIP with outputs, selected settings, paired seed-level results and a checksum manifest. It does **not** include copied raw geographical inputs or WP2-B2-R FULL evidence by default.

## 8. Gates to WP2-D / paper-ready claims

**G1 (code equivalence):** reference WP2-C variant matches original WP2-B2-R run at identical truth, sites, budget and seed within numerical tolerance (verified on all three city pilots).

**G2 (correct pairing):** across perturbations and time thresholds, `city × profile × scenario × seed` has exactly one validity hash and one geolocation hash. Across all policies at fixed coreset, the oracle loss is shared.

**G3 (genuine holdout):** three train-fold choices are frozen prior to TEST, no held-out outcomes used for tuning, and seed overlap = 0.

**G4 (statistical unit):** full analysis averages each fixed cell within seed before inference; never treats city × scenario records as independent city observations.

**G5 (research interpretation):** if tuned method is worse than frozen reference on holdout, report this prominently; no retrospective hyperparameter replacement or redefinition of primary outcomes.

**G6 (external validity):** independently validated true POI records (frozen 304-sample design) and stronger data coverage needed before claims about actual Uzbek-city POI quality or practical planning improvement.

## 9. Threats and limitations

- POI truth and observational errors are synthetic, not field-confirmed; source disagreement is not a correctness label.
- Only grocery category, two hypothetical facilities, and constrained 2.5-km AOIs. Real facility constraints/capacities missing.
- Three fixed urban AOIs; different city sizes, urban form and dataset coverage may confound apparent differences. No claim of population-representative cross-city generalization.
- 2020 population grid is a modeled population proxy, not household census ground truth.
- Travel time derived from OSM walking distance / 1.2 m/s; intersection delays, walking accessibility barriers and service opening hours absent.
- A one-step screened heuristic with assumed posterior; no proof of global multi-step policy optimality.
- Full robustness conclusions conditional on the synthetic DGP and fixed eligible POI set. Unknown-unknown missing POIs not modeled.

## 10. Expected deliverables

1. `WP2C_tuning.csv` and `selected_hyperparameters.json` (three frozen holdout folds).
2. `WP2C_heldout_results.csv`, `WP2C_heldout_paired.csv`, `WP2C_heldout_seed_statistics.json`, plus city/scenario summaries.
3. `WP2C_sensitivity_results.csv`, `WP2C_sensitivity_paired.csv`, `WP2C_sensitivity_summary.csv`.
4. `run_config.json`, per-evaluation sealed checkpoints, `checksum_manifest.json`, `run_summary.json`, downloadable evidence ZIP.
5. Interpretation memo separating previously confirmed WP2-B2 result, WP2-C exploratory results and missing real-world validation.

**Never claim these experiments identify actual POI errors or support planning deployment without external verification.**
