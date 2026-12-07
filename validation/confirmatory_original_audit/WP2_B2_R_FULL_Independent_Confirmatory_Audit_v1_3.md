# DRAV-15 — WP2-B2-R FULL Confirmatory Evidence Audit v1.3

**Audit date:** 12 November 2026  
**Input:** `DRAV15_WP2_B2_R_EVIDENCE_v1_2_FULL.zip`  
**Technical determination:** **PASS (29/29 checks)**  
**Scientific determination:** **CONFIRMATORY SUPPORT — conditional on synthetic model and three fixed AOIs**  
**Next gate:** **GO for WP2-C computational robustness; HOLD for real-world efficacy/generalization claims.**

## 1. Scope and independent checks

The input ZIP contains **2,160 / 2,160 blocks**, **60,480 policy/budget rows**, **302,400 audit-action rows**, and **30 new Monte Carlo seeds**. Its 2,160 block triplets (CSV, actions CSV, JSON) pass per-block SHA-256 checks and declared row counts. ZIP CRC checks, all 16 manifest hashes, source/analysis/protocol snapshot hashes, paired truth and geography-shift invariants, outcome formula, input dimensions, missing/duplicate records, and action-level cross-checks pass. The 29 checks are listed in `integrity_checks.csv`.

The audit independently recalculates the primary outcome and summary statistics from the archived result rows and verifies code/protocol snapshots and evidence consistency. **It does not rerun all 2,160 simulation blocks from the original geodata.**

## 2. Prespecified primary hypothesis (B=10)

For each independent Monte Carlo seed `s`, compute `Δ_s = mean_{72 fixed design cells} [regret(static_DRAV) - regret(adaptive_DRAV)]`. Thus 30 seed-level paired effects, **not** 2,160 independent urban observations, form the inferential sample.

| Metric | Independently checked result |
|---|---:|
| Adaptive DRAV mean regret | **0.00261283** |
| Static DRAV mean regret | **0.00339348** |
| Paired mean gain Δ (Static − Adaptive) | **0.00078066** |
| Relative reduction vs Static | **23.00%** |
| 95% Student-t CI for gain | **[0.00062730, 0.00093402]** |
| Original 19,999 sign-flip Monte Carlo two-sided p | **0.00005** (simulation resolution floor) |
| Independently computed paired t-test two-sided p | **2.63 × 10⁻¹¹** (model-conditional) |
| Seeds with positive / negative gain | **29 / 1** |
| Fixed cells favoring Adaptive / Static / tied | **301 / 81 / 1,778** (N=2,160) |

**Interpretation:** The primary hypothesis is supported under this frozen fixed-geometry, synthetic validity-and-error model. Do not equate this CI with inference to all Uzbek cities or real POI error rates. The observed sign-flip p-value is an estimate at the permutation resolution and should be described as *Monte Carlo p = 0.00005 (minimum attainable with 19,999 draws)*, not as an exact tail probability.

## 3. All algorithms at B=10

| Policy | Mean regret | Median regret |
|---|---:|---:|
| adaptive_DRAV | 0.002613 | 0.000000 |
| source_disagreement | 0.003107 | 0.000000 |
| marginal_coverage | 0.003170 | 0.000000 |
| static_DRAV | 0.003393 | 0.000000 |
| adaptive_entropy | 0.005844 | 0.000638 |
| random | 0.005897 | 0.000761 |
| spatial_stratified | 0.005940 | 0.000639 |

Secondary policy contrasts in the evidence are exploratory. The originally specified Holm adjustment applies to five nonprimary contrasts. Zero-audit baseline and other budgets must not be treated as newly preregistered primary tests.

## 4. Heterogeneity of the primary contrast (descriptive only)

### Geography

| AOI | Adaptive mean | Static mean | Mean gain | Adaptive wins / losses / ties |
|---|---:|---:|---:|---:|
| Nukus | 0.004669 | 0.006451 | 0.001781 | 187 / 37 / 496 |
| Samarkand | 0.001300 | 0.001424 | 0.000124 | 40 / 26 / 654 |
| Tashkent | 0.001869 | 0.002305 | 0.000437 | 74 / 18 / 628 |

These are **fixed 2.5 km AOIs** centered in three cities, not independent sample cities. Nukus has the largest absolute modeled benefit; Samarkand has the smallest. These are descriptive differences, not externally validated transfer effects.

### Travel-time thresholds

| Walk threshold | Adaptive mean | Static mean | Mean gain |
|---|---:|---:|---:|
| 5 minutes | 0.001115 | 0.001440 | 0.000325 |
| 8 minutes | 0.003206 | 0.004457 | 0.001251 |
| 10 minutes | 0.003518 | 0.004284 | 0.000766 |

### Synthetic error regimes

| Scenario | Adaptive mean | Static mean | Mean gain |
|---|---:|---:|---:|
| label_geo_stress | 0.003760 | 0.004152 | 0.000392 |
| model_consistent | 0.000755 | 0.000930 | 0.000176 |
| source_miscalibrated | 0.002132 | 0.003097 | 0.000965 |
| spatial_heavy | 0.003804 | 0.005394 | 0.001590 |

The largest modeled gain appears under `spatial_heavy` (0.001590); the smallest under `model_consistent` (0.000176). No multiplicity-adjusted inferential significance is claimed for these breakdowns.

## 5. Budget-response and nonmonotonicity

| Verification budget | Adaptive mean regret | Zero-regret fraction |
|---|---:|---:|
| 0 | 0.006049 | 41.34% |
| 5 | 0.003403 | 60.51% |
| 10 | 0.002613 | 65.65% |
| 20 | 0.001527 | 76.34% |

Across 7 algorithms × 2,160 fixed cells × 3 budget transitions, **1,010 of 45,360 transitions (2.23%)** increased *realized* regret rather than lowering it. Adaptive DRAV accounts for 119 of 6,480 transitions (1.84%). This is compatible with scenario-specific realization risk: improved information does not ensure that every individual realized choice improves. The budget-10 comparison also includes **82.31% tied cells** (1,778/2,160). These large numbers of ties must be disclosed alongside the mean effect.

## 6. Reproducibility and methodological cautions

- The audit confirms cross-threshold frozen POI validity and geolocation-shift hashes, 30 specified seeds (IDs 20270101–20270130, **seed identifiers, not calendar dates**), seven policy labels and all expected grids.
- **Model dependence:** POI truth labels, source errors, group outages and geolocation perturbations are synthetic. POI prior probabilities (0.96, 0.83, 0.72) and group outage probability (0.08) are assumptions, not empirical calibration.
- **Decision restrictions:** exactly two hypothetical sites, selected from an 80-node coreset, without permitting, land availability, capacity or construction-cost validation. The 35%-inventory profile is counterfactual.
- **Geo computation:** geolocation stress uses an approximate Euclidean correction to network distances; it does not reroute or re-snap perturbed POIs.
- **Equity:** spatial quadrants are geographic proxies, not socioeconomic population groups; avoid claims about demographic equity.
- **Adaptive method scope:** screened (12 candidates per step) one-step Bayesian EVSI; not a globally optimal multi-step search policy.
- **Inference scope:** the 30 Monte Carlo seed replicates quantify synthetic outcome uncertainty conditional on **three fixed AOIs** and fixed design weights, not uncertainty across a population of cities.
- **Forensic scope:** manifest, code snapshots, formula and tabular evidence consistency were audited; a fresh full rerun from original WP1 source data was not undertaken.

## 7. Decision gate and follow-up protocol

**GO — WP2-C computational validation:** preserve the entire FULL ZIP and source/protocol fingerprints, and run additional frozen sensitivity tests targeting (i) prior/outage misspecification, (ii) spatial error strength, (iii) audit shortlist length and candidate-site coreset stability, and (iv) budget efficiency and runtime. Clearly distinguish fresh robustness trials from the preregistered primary confirmation.

**HOLD — real-world claims:** independently and blindly verify the frozen 304-POI sampling frame, assess duplicate POIs and service taxonomy, calibrate source-reliability estimates, then evaluate on held-out POI records or geography with decisions fixed before revealing labels. Report missingness and non-verifiable labels. Do not claim actual citywide service coverage, equitable policy outcomes or buildable siting solutions until those steps are done.

**Manuscript-safe provisional statement:** “In a preregistered, seed-paired synthetic uncertainty benchmark built on three fixed Uzbekistan urban AOIs, adaptive sequential verification reduced mean decision regret by 23.0% relative to a static decision-aware shortlist at a ten-record audit budget (seed-level mean paired difference 0.000781, 95% CI 0.000627–0.000934; 30 Monte Carlo seeds). Real POI validity and siting feasibility remain unverified.”

## 8. Audit outputs

`audit_full.py` performs the independent checks; `independent_audit_summary.json`, `integrity_checks.csv`, `independent_seed_level_primary.csv`, and disaggregated results CSV files provide rechecking evidence. The original evidence archive remains unmodified.
