"""WP2-B2-R v1.2 preregistered confirmatory contrasts.

Experimental units for Monte-Carlo uncertainty are fresh seeds. 3 cities, all
scenarios, thresholds and inventory profiles are fixed design cells, NOT
independent observations of real-city generalization. Truth is synthetic.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

VERSION='WP2_B2_R_v1.2_seed_level_analysis'
KEYS=['city','minutes','profile','scenario','seed','budget']
SEED_COLS=['seed']
POLICY='adaptive_DRAV'
PRIMARY='static_DRAV'


def _write_csv(path, df):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');df.to_csv(tmp,index=False);tmp.replace(path)


def paired_seed_effect(df, comparator, budget=10):
    one=df[df.budget==budget]
    p=one[one.policy==POLICY][KEYS+['regret']].rename(columns={'regret':'adaptive_regret'})
    q=one[one.policy==comparator][KEYS+['regret']].rename(columns={'regret':'competitor_regret'})
    merged=p.merge(q,on=KEYS,how='outer',indicator=True,validate='one_to_one')
    if not (merged['_merge']=='both').all():
        raise AssertionError('Missing paired experiment cells')
    merged=merged.drop(columns='_merge')
    merged['gain']=merged.competitor_regret-merged.adaptive_regret
    n_per_seed=merged.groupby('seed').size()
    if n_per_seed.nunique()!=1:
        raise AssertionError('Different design-cell count across seeds')
    seed_effect=merged.groupby('seed',as_index=False).agg(
        competitor_minus_adaptive=('gain','mean'),
        adaptive_mean_regret=('adaptive_regret','mean'),
        competitor_mean_regret=('competitor_regret','mean'),
        n_design_cells=('gain','size'))
    return merged,seed_effect


def _paired_test(values, name, bootstrap_reps=10000, permutation_reps=19999):
    y=np.asarray(values,float);n=len(y)
    mean=float(y.mean())
    data={'comparator':name,'independent_monte_carlo_seeds':n,
          'mean_competitor_minus_adaptive':mean,'direction':'positive favors Adaptive DRAV',
          'inference_scope':'Fixed 3 WP1 AOIs / modeled scenarios / two synthetic inventories; NOT independent cities or POI accuracy'}
    if n<3:
        data.update(ci95_t_lower=None,ci95_t_upper=None,ci95_boot_lower=None,ci95_boot_upper=None,
                    two_sided_signflip_p=None,independent_inference='NOT_PERFORMED: <3 seeds')
        return data
    sem=float(stats.sem(y));c=float(stats.t.ppf(.975,n-1))*sem
    rng=np.random.default_rng(703000+sum(map(ord,name)))
    # Standard nonparametric bootstrap of independent seed-level paired effects.
    bt=np.empty(bootstrap_reps,float)
    for i in range(bootstrap_reps):
        bt[i]=np.mean(y[rng.integers(0,n,n)])
    # Sign-flip randomization of the centered paired no-effect null;
    # test is conditional on symmetric exchangeability of paired seed effects.
    count=0
    observed=abs(mean)
    for _ in range(permutation_reps):
        signed=y*rng.choice(np.array([-1.0,1.0]),size=n)
        count+=int(abs(signed.mean())>=observed-1e-15)
    p=(count+1)/(permutation_reps+1)
    data.update(ci95_t_lower=mean-c,ci95_t_upper=mean+c,
                ci95_boot_lower=float(np.quantile(bt,.025)),ci95_boot_upper=float(np.quantile(bt,.975)),
                two_sided_signflip_p=float(p),independent_inference='SEED_LEVEL_CONDITIONAL')
    return data


def _holm_unadjusted(pvals):
    """Holm adjustment of non-primary contrast p-values."""
    p=np.asarray(pvals,float)
    order=np.argsort(p);m=len(p);adjusted=np.empty(m,float)
    running=0.
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]);adjusted[idx]=min(1.,running)
    return adjusted


def produce_confirmatory_tables(df, actions, output, primary_budget=10, expected_seeds=None):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    seeds=sorted(int(x) for x in df.seed.unique())
    if expected_seeds is not None and seeds!=sorted(map(int,expected_seeds)):
        raise AssertionError(f'Seed set mismatch {seeds} != {expected_seeds}')
    comps=sorted(set(df.policy)-{POLICY})
    if PRIMARY not in comps or primary_budget not in set(df.budget):
        raise AssertionError('Missing preregistered contrast')
    seen_key=df[KEYS+['policy']]
    if seen_key.duplicated().any():raise AssertionError('Duplicate paired key')
    summary=[];seed_frames=[];cell_frames=[]
    for comp in comps:
        paired,per_seed=paired_seed_effect(df,comp,primary_budget)
        seed_frames.append(per_seed.assign(comparator=comp))
        cell_frames.append(paired.assign(comparator=comp))
        summary.append(_paired_test(per_seed.competitor_minus_adaptive.to_numpy(),comp))
    infer=pd.DataFrame(summary)
    infer['comparison_role']=np.where(infer.comparator==PRIMARY,'PREREGISTERED_PRIMARY','EXPLORATORY_SECONDARY')
    infer['holm_secondary_p']=np.nan
    if len(seeds)>=3:
        ix=infer.index[infer.comparison_role=='EXPLORATORY_SECONDARY']
        infer.loc[ix,'holm_secondary_p']=_holm_unadjusted(infer.loc[ix,'two_sided_signflip_p'])
    _write_csv(out/'WP2B2R_confirmatory_seed_effects.csv',pd.concat(seed_frames,ignore_index=True))
    _write_csv(out/'WP2B2R_confirmatory_contrasts.csv',infer)
    paired=pd.concat(cell_frames,ignore_index=True)
    # Equal-weighted descriptive fixed-stratum tables, not independent inferential samples.
    group_cols=['city','minutes','profile','scenario','comparator']
    strat=paired.groupby(group_cols,as_index=False).agg(
        n_paired_cells=('gain','size'),
        mean_competitor_minus_adaptive=('gain','mean'),
        adaptive_regret=('adaptive_regret','mean'),comparator_regret=('competitor_regret','mean'),
        adaptive_wins=('gain',lambda a:int(np.sum(np.asarray(a)>1e-10))),
        adaptive_losses=('gain',lambda a:int(np.sum(np.asarray(a)<-1e-10))),
        ties=('gain',lambda a:int(np.sum(abs(np.asarray(a))<=1e-10))))
    _write_csv(out/'WP2B2R_stratum_effects.csv',strat)
    # More compact per factor tables.
    for factor in ['city','minutes','profile','scenario']:
        agg=paired.groupby([factor,'comparator'],as_index=False).agg(
          n_paired_cells=('gain','size'),mean_gain=('gain','mean'),
          mean_adaptive_regret=('adaptive_regret','mean'),
          mean_comparator_regret=('competitor_regret','mean'))
        _write_csv(out/f'WP2B2R_by_{factor}.csv',agg)
    risk=df.groupby(['policy','budget'],as_index=False).agg(
        n_cases=('regret','size'),mean_regret=('regret','mean'),
        median_regret=('regret','median'),zero_regret_share=('regret',lambda x:float((np.asarray(x)<=1e-10).mean())),
        mean_population_coverage=('population_coverage','mean'),
        mean_quadrant_gap=('quadrant_gap','mean'))
    _write_csv(out/'WP2B2R_budget_policy.csv',risk)
    # Nonmonotonic realized regret by identical city/scenario/profile/minute/seed/policy.
    ord_df=df.sort_values(['city','minutes','profile','scenario','seed','policy','budget']).copy()
    ord_df['regret_delta_from_previous_budget']=ord_df.groupby(
        ['city','minutes','profile','scenario','seed','policy']).regret.diff()
    nm=ord_df[ord_df.regret_delta_from_previous_budget>1e-10].copy()
    _write_csv(out/'WP2B2R_realized_regret_increases.csv',nm)
    # Directly observed action changes (no oracle involved).
    activity=actions.groupby('policy',as_index=False).agg(
        inspections=('step','size'),decision_changes=('decision_changed','sum'),
        unique_audited_ids=('audited_candidate','nunique'))
    activity['decision_change_rate']=activity.decision_changes/activity.inspections
    _write_csv(out/'WP2B2R_action_diagnostics.csv',activity)
    primary=infer[infer.comparator==PRIMARY].iloc[0].to_dict()
    return {'analysis_version':VERSION,'primary_comparator':PRIMARY,'primary_budget':int(primary_budget),
            'n_independent_monte_carlo_seeds':len(seeds),
            'n_fixed_design_cells_per_seed':int(paired[paired.comparator==PRIMARY].groupby('seed').size().iloc[0]),
            'primary_mean_static_minus_adaptive':primary['mean_competitor_minus_adaptive'],
            'primary_t_ci95': [primary['ci95_t_lower'],primary['ci95_t_upper']],
            'primary_p_two_sided_signflip':primary['two_sided_signflip_p'],
            'primary_inference_status':primary['independent_inference'],
            'n_nonmonotonic_case_budget_transitions':int(len(nm)),
            'warning':'Synthetic truth; fixed three AOIs; seed-level uncertainty only; no real-world coverage/equity generalization'}
