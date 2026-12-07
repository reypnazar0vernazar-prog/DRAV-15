# DRAV-15 | WP2-B2-R v1.2 Corrected Confirmatory Protocol

**Frozen before generating full-campaign outcomes.** Version: 2026-11-11.

## Research question and preregistered contrast

Can **adaptive myopic verification** lower a fixed, model-conditional siting decision's regret compared with the *static one-time DRAV shortlist*, with the **same verification budget of 10 POI records**? Primary contrast: (Static DRAV regret) – (Adaptive DRAV regret); positive favors Adaptive DRAV. A one-sided positive conclusion may be discussed **only after** the prespecified two-sided test and interval; zero can remain inside CI. No outcome-contingent stopping or selection of favorable budgets, cities, time thresholds or scenarios.

## Frozen design

- Input: `DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip` (exact archive checksum persisted in config); true OSM walking graph + OSM/Overture POI coordinates + GHSL-2020 demand proxy.
- Geographies: Tashkent, Samarkand, Nukus, **only WP1's 2.5-km evaluation AOIs**. No citywide or population-subgroup inference.
- Inventory: `observed_inventory`, and `service_stress_0.35` (same preselected 35%-retained synthetic inventory (inventory selection seed 20261001) for all seeds, all walk thresholds, all policies).
- Scenarios: `model_consistent`, `spatial_heavy`, `source_miscalibrated`, `label_geo_stress`. They are synthetic assumptions, not empirically calibrated.
- Walk windows: **5, 8, 10 minutes**. Same POI validity vector and same synthetic geolocation shift **across all three windows** for each city × inventory profile × scenario × seed. Only walk reachability matrix and threshold-specific site optimization are allowed to differ.
- Seeds: **20270101…20270130 inclusive** (30 untouched seeds, no overlap with PILOT 20261110–20261113 or development smoke 20261201). Seed counter indexes Monte Carlo replications, *not years or dates*.
- 7 policies: adaptive_DRAV, static_DRAV, random, adaptive_entropy, source_disagreement, spatial_stratified, marginal_coverage.
- Budgets: **0, 5, 10, 20** verified POI records. Primary uses budget **10**; all other budgets are secondary.
- Restriction: **exactly two hypothetical, possibly nonbuildable candidate sites** selected via exhaustive search over a 80-node spatial coreset, with OSM shortest-path reach; oracle is *restricted to that same frozen candidate set*. `Grocery` category only. Spatial quadrants are **geographic proxies**, not measured demographic or social equity.
- Methods: myopic EVSI screened to 12 candidate POIs per step; unverified POI validity group model has assumed prior outage 0.08 and source-validity priors 0.96/0.83/0.72. No claims of optimal multi-step active-learning policy.
- Label/coordinate stress modifies network reach by an approximate Euclidean distance correction, **not recomputed snapping/network routing**. This is a sensitivity model, not a field-validated geospatial error generator.

## Primary outcome and statistical unit

- Regret: full synthetic-truth loss of selected pair **minus** synthetic-oracle loss on exactly the same 80-site coreset; clip only numerical negative round-off.
- For each seed, average the paired contrast across **3 cities × 2 inventories × 4 scenarios × 3 thresholds = 72 fixed design cells**, each equally weighted. This produces **30 seed-level paired contrasts**, which are the Monte Carlo independent units **conditional on the three fixed AOIs and chosen design**.
- Primary statistical interval: two-sided 95% Student-t CI over 30 seed-level paired effects. Also report 10,000 seed-resampled bootstrap percentile 95% CI, and two-sided 19,999-repetition sign-flip randomization p (seeded deterministically). These are conditional Monte Carlo uncertainty estimates, not CIs across an urban population.
- Secondary six policy comparisons include the primary comparator; for **the five non-primary competitors** report Holm-adjusted p-values. Cross-budget, cross-city/scenario/time comparisons are descriptive, not multiplicity-adjusted evidence of superiority.
- Show ties/wins/losses, zero-regret fraction, budget curves, per-city/time/profile/scenario effects, nonmonotonic realized regret, decision changes. Include null, conflicting and negative results.

## Integrity gates

- All required WP1 geodata must exist; do not download fresh layers during confirmatory analysis.
- Source and input SHA-256, protocol hash, analysis module hash, configuration equality checked before resuming. Corrupt or partially complete checkpoint **fails closed**; no silent reuse.
- Equal POI validity hash **and** geolocation-shift hash across walk thresholds for the same city × profile × scenario × seed; within-block hash identical for all policies and budgets. Reachability hashes may differ by threshold.
- Exactly **2,160** blocks = 3 × 3 × 2 × 4 × 30; **60,480** policy-budget rows = 2,160 × 7 × 4; **302,400** audit-action rows = 2,160 × 7 × 20. This computation is substantial; checkpoint at each block.
- No duplicated policy/budget block keys; oracle loss identity, nonnegative regret, complete actions, matched truth and no duplicate POI audit.

## Boundaries on research claims

All POI existence/validity, source/label errors and group failures are **synthetic**. OSM–Overture mismatch is not an observed error label. POI existence and accessibility quality in Uzbekistan have **not** been validated in the field. No causal, public-policy equity, real siting feasibility or true real-world model advantage follows from this experiment. A separate, independent, blinded human review of the previously frozen 304-record sample is required for empirical POI validity claims.
