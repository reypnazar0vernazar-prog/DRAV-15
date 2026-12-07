"""DRAV-15 WP2-C v1.0: sensitivity and leave-one-city-out protocol.

No physical POI truth is available: all valid/invalid labels are synthetic.
WP2-B2-R source is imported unchanged; no confirmatory data or code is rewritten.
"""
from __future__ import annotations
import json, hashlib, os, time, itertools, zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from wp2a_core import extract_inputs, audit_poi, fingerprint, atomic_json
from drav_b2 import (setup_problem, frozen_truth_fixture, GroupOutagePosterior,
                     audit_one_step_scores, choose_policy, grid_groups,
                     scenario_reach, stable_seed, SCENARIOS, PROFILES)

VERSION='WP2C_v1.0_2026-11-12'
WP1_SHA='00f3409263e3b70773d32fcf8a610071f383d2cbf98bacd779c6b7cb269aa9db'
CITIES=('Tashkent','Samarkand','Nukus')
FROZEN_FULL_SEEDS=range(20270101,20270131)
TRAIN_FULL=tuple(range(20281101,20281107))
TEST_FULL=tuple(range(20281201,20281231))
SENS_FULL=tuple(range(20290101,20290107))

@dataclass(frozen=True)
class Variant:
    evsi_cap:int=12
    outage_prior:float=.08
    prior_logit_shift:float=0.
    model_group_m:int=800
    max_sites:int=80

    def validate(self):
        assert self.evsi_cap>=1 and self.max_sites in (40,60,80)
        assert 0<self.outage_prior<1 and self.model_group_m>0
        assert np.isfinite(self.prior_logit_shift)

    def token(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()[:12]

DEFAULT=Variant()


def _checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def evaluate_variant(problem, scenario:str, seed:int, variant:Variant,
                     policies=('adaptive_DRAV','static_DRAV'), budget:int=10):
    """Equal truth + geolocation across policies and variant hyperparameters.

    scenario truth uses BASELINE WP2-B2-R group 800 m and nominal priors,
    regardless of the posterior group and prior settings in `variant`.
    Sites are chosen without seeing truth; oracle recomputed per site coreset.
    """
    variant.validate()
    if budget>problem['n']:
        raise ValueError('Audit budget greater than candidate count')
    truth, failed, delta, truth_sha, geo_sha=frozen_truth_fixture(problem,scenario,seed)
    true_A=scenario_reach(problem['A'],problem['dist'],problem['poi_xy'],
                          problem['demand_xy'],problem['minutes']*72,scenario,delta_xy=delta)
    reach_sha=_checksum(true_A)
    residual=(~true_A[truth.astype(bool)].any(axis=0)).astype(float) if truth.any() else np.ones(problem['A'].shape[1])
    oracle_pair,oracle_loss=problem['solver'].solve(problem['w']*residual)
    assumed_p=np.clip(expit(logit(problem['pr'])+variant.prior_logit_shift),1e-6,1-1e-6)
    model_groups=grid_groups(problem['poi_xy'], variant.model_group_m)
    out=[]
    for policy in policies:
        post=GroupOutagePosterior(assumed_p,model_groups,problem['A'],
                                  outage_prior=variant.outage_prior)
        rng=np.random.default_rng(stable_seed('v1.2_policy',problem['city'],problem['minutes'],
                                               problem['profile'],scenario,seed,policy))
        if policy=='static_DRAV':
            score,impact=audit_one_step_scores(post,problem['solver'],problem['w'],cap=variant.evsi_cap)
            static_rank=np.asarray(sorted(range(problem['n']),
                         key=lambda i:(-score[i],-impact[i],i)))
        else:
            static_rank=np.arange(problem['n'])
        group_counts=np.zeros(int(model_groups.max())+1,dtype=int)
        t0=time.perf_counter()
        decision_changes=0; seq=[]
        previous=None
        for t in range(budget):
            old_pair,_=problem['solver'].solve(problem['w']*post.residual())
            ii=choose_policy(policy,post,problem['solver'],problem['w'],rng,seq,
                            problem['mismatch'],group_counts,static_rank,variant.evsi_cap)
            if ii<0 or ii in seq:raise AssertionError('Repeated/invalid POI inspection')
            outcome=int(truth[ii]);post.record(ii,outcome)
            group_counts[model_groups[ii]]+=1;seq.append(ii)
            new_pair,_=problem['solver'].solve(problem['w']*post.residual())
            decision_changes+=int(new_pair!=old_pair)
        pair,post_loss=problem['solver'].solve(problem['w']*post.residual())
        actual_loss=float(problem['w']@(residual*(~problem['solver'].site_reach(pair))))
        if actual_loss < oracle_loss-3e-6:raise AssertionError('Oracle violated')
        regret=max(0.,actual_loss-oracle_loss)
        out.append(dict(city=problem['city'],minutes=problem['minutes'],profile=problem['profile'],
                 scenario=scenario,seed=int(seed),policy=policy,budget=int(budget),
                 regret=regret,actual_loss=actual_loss,oracle_loss=oracle_loss,posterior_loss=post_loss,
                 variant_id=variant.token(),evsi_cap=variant.evsi_cap,
                 outage_prior=variant.outage_prior,prior_logit_shift=variant.prior_logit_shift,
                 model_group_m=variant.model_group_m,max_sites=variant.max_sites,
                 candidate_sites=len(problem['sites']),n_poi=problem['n'],
                 truth_validity_sha256=truth_sha,geo_shift_sha256=geo_sha,reach_sha256=reach_sha,
                 truth_failed_groups=failed,decision_changes=decision_changes,
                 audited_sequence_digest=_checksum(np.asarray(seq,dtype=np.int32)),
                 runtime_seconds=time.perf_counter()-t0))
    return pd.DataFrame(out)


def paired_results(df, adaptive='adaptive_DRAV', comparator='static_DRAV'):
    keys=['city','minutes','profile','scenario','seed','variant_id','budget']
    a=df[df.policy==adaptive][keys+['regret']].rename(columns={'regret':'adaptive_regret'})
    b=df[df.policy==comparator][keys+['regret']].rename(columns={'regret':'comparator_regret'})
    joined=a.merge(b,on=keys,how='outer',indicator=True,validate='one_to_one')
    if (joined['_merge']!='both').any():raise AssertionError('Not paired')
    joined=joined.drop(columns=['_merge'])
    joined['gain']=joined.comparator_regret-joined.adaptive_regret
    return joined


def seed_interval(df, label='comparison', bootstrap=3000, signflips=4999):
    """Inference only on independently randomized Monte Carlo seed aggregates.
    Study cities and scenario cells are fixed, not independent draws of cities.
    """
    seed=df.groupby('seed',as_index=False).agg(gain=('gain','mean'))
    y=seed.gain.to_numpy(float);n=len(y);mean=float(np.mean(y))
    d=dict(label=label,seeds=int(n),mean_gain=mean,
           wins=int(np.sum(y>1e-10)),losses=int(np.sum(y < -1e-10)),
           ties=int(np.sum(np.abs(y)<=1e-10)),ci_lower=None,ci_upper=None,
           bootstrap_lower=None,bootstrap_upper=None,signflip_p=None)
    if n>=3:
        ci=stats.t.ppf(.975,n-1)*stats.sem(y)
        rng=np.random.default_rng(stable_seed('wp2c_stat',label,n))
        bt=np.mean(y[rng.integers(0,n,(bootstrap,n))],axis=1)
        sf=np.abs(np.mean(y*rng.choice([-1,1],size=(signflips,n)),axis=1))
        p=(1+np.sum(sf>=abs(mean)-1e-15))/(signflips+1)
        d.update(ci_lower=float(mean-ci),ci_upper=float(mean+ci),
                 bootstrap_lower=float(np.quantile(bt,.025)),
                 bootstrap_upper=float(np.quantile(bt,.975)),signflip_p=float(p))
    return d


def mode_settings(mode):
    if mode=='SMOKE':
        return dict(train_seeds=(20281001,),test_seeds=(20281021,),sens_seeds=(20281031,),
                    profiles=('observed_inventory',),scenarios=('model_consistent',),
                    test_minutes=(8,),train_minutes=(8,),
                    tune_caps=(4,12),tune_qs=(.08,),sens_enable=True)
    if mode=='PILOT':
        return dict(train_seeds=(20281001,20281002),test_seeds=tuple(range(20281021,20281025)),
                    sens_seeds=(20281031,20281032),profiles=('observed_inventory',),
                    scenarios=('model_consistent','source_miscalibrated'),
                    test_minutes=(5,8,10),train_minutes=(8,),
                    tune_caps=(4,12,24),tune_qs=(.04,.08,.16),sens_enable=True)
    if mode=='FULL':
        return dict(train_seeds=TRAIN_FULL,test_seeds=TEST_FULL,sens_seeds=SENS_FULL,
                    profiles=PROFILES,scenarios=SCENARIOS,test_minutes=(5,8,10),
                    train_minutes=(8,),tune_caps=(4,12,24),tune_qs=(.04,.08,.16),sens_enable=True)
    raise ValueError('MODE must be SMOKE, PILOT, or FULL')


def sensitivity_variants():
    # one-factor-at-a-time, no post hoc multivariate optimization
    mods=[DEFAULT,Variant(evsi_cap=4),Variant(evsi_cap=24),
          Variant(outage_prior=.04),Variant(outage_prior=.16),
          Variant(prior_logit_shift=-.6),Variant(prior_logit_shift=.6),
          Variant(model_group_m=400),Variant(model_group_m=1200),
          Variant(max_sites=40),Variant(max_sites=60)]
    return list({v.token():v for v in mods}.values())


def _safe_record(path, rows, provenance):
    """Write sealed one-unit checkpoint, refuse altered/partial checkpoints."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload={'provenance':provenance,'rows':rows.to_dict('records')}
    payload_bytes=json.dumps(payload,sort_keys=True,default=float,allow_nan=False).encode()
    checksum=hashlib.sha256(payload_bytes).hexdigest()
    envelope={'sha256':checksum,'body':payload}
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(envelope,allow_nan=False))
    os.replace(tmp,path)


def _restore_record(path, provenance):
    path=Path(path)
    if not path.exists():return None
    envelope=json.loads(path.read_text())
    p=envelope.get('body');a=envelope.get('sha256')
    if p is None or hashlib.sha256(json.dumps(p,sort_keys=True,default=float,allow_nan=False).encode()).hexdigest()!=a:
        raise RuntimeError('Checkpoint invalid/corrupt: '+str(path))
    if p['provenance']!=provenance:raise RuntimeError('Checkpoint provenance mismatch '+str(path))
    return pd.DataFrame(p['rows'])


def _zip_export(folder, outpath):
    folder=Path(folder);outpath=Path(outpath)
    with zipfile.ZipFile(outpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file() and not ('_extracted' in p.parts):
                z.write(p,p.relative_to(folder))
    return outpath


def run_experiment(wp1_zip, output, mode='SMOKE', phase='ALL', log=print):
    """Frozen train on two cities, test on one; separate descriptive sensitivity.

    NOTE: phase may be TUNE, TEST, SENS, ALL. All phases share sealed config.
    TEST refuses to run without a precommitted selection file created by TUNE.
    """
    t_begin=time.monotonic()
    wp1_zip=Path(wp1_zip).resolve();output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if not wp1_zip.is_file():raise FileNotFoundError(wp1_zip)
    if fingerprint(wp1_zip)!=WP1_SHA:raise RuntimeError('WP1 SHA-256 does not match frozen evidence')
    settings=mode_settings(mode)
    if phase not in ('ALL','TUNE','TEST','SENS'):raise ValueError('Invalid phase')
    overlap=set(settings['train_seeds'])&set(settings['test_seeds'])
    if overlap or (set(settings['train_seeds'])|set(settings['test_seeds'])) & set(FROZEN_FULL_SEEDS):
        raise AssertionError('Training/test/confirmatory seed overlap')
    source={p: fingerprint(Path(__file__).with_name(p)) for p in
            ['wp2c_engine.py','wp2a_core.py','drav_b2.py','WP2_C_PROTOCOL_v1_0.md']}
    config={'version':VERSION,'mode':mode,'wp1_sha256':WP1_SHA,'settings':settings,
            'source_sha256':source,'truth':'synthetic','geographies':list(CITIES),
            'transfer':'hyperparameter-only leave-one-city-out',
            'primary_test_metric':'paired Static−Adaptive regret at B=10 over heldout AOI',
            'planned_inference_unit':'Monte Carlo seed, cities fixed'}
    config=json.loads(json.dumps(config,sort_keys=True))  # round-trip tuples to JSON arrays for immutable resume check
    cfile=output/'run_config.json'
    if cfile.exists() and json.loads(cfile.read_text())!=config:
        raise RuntimeError('Config/input/source changed: choose a NEW output directory')
    if not cfile.exists():atomic_json(cfile,config)
    inputs=extract_inputs(wp1_zip,output/'_extracted')
    cities={name:audit_poi(inputs/name,name) for name in CITIES}
    problem_cache={}
    def getproblem(city, minute, profile, sites):
        key=(city,minute,profile,sites)
        if key not in problem_cache:
            problem_cache[key]=setup_problem(cities[city],minute,profile,
                        instance_seed=20261001,max_sites=sites)
        return problem_cache[key]
    def execute(city,minute,profile,scenario,seed,variant,policies,stage,fold):
        entry=dict(stage=stage,fold=fold,city=city,minutes=int(minute),profile=profile,
                   scenario=scenario,seed=int(seed),variant=asdict(variant),policies=list(policies),budget=10)
        name=hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest()[:24]+'.json'
        dst=output/'checkpoints'/stage/name
        restored=_restore_record(dst,entry)
        if restored is not None:return restored
        p=getproblem(city,minute,profile,variant.max_sites)
        rows=evaluate_variant(p,scenario,seed,variant,policies=policies,budget=10)
        _safe_record(dst,rows,entry)
        return rows
    # FULL datasets never used for tuning. Each fold selects on OTHER two cities.
    selected_file=output/'selected_hyperparameters.json'
    tune_file=output/'WP2C_tuning.csv'
    if phase in ('ALL','TUNE'):
        if selected_file.exists() or tune_file.exists():
            if not (selected_file.exists() and tune_file.exists()):
                raise RuntimeError('Partial tuning state')
            chosen=json.loads(selected_file.read_text())
            tune=pd.read_csv(tune_file)
            if set(chosen)!=set(CITIES):raise RuntimeError('Missing fold selections')
            log('[CHECKPOINT] Frozen cross-city hyperparameter selections loaded')
        else:
            tuning=[]; chosen={}
            # ALL training outcomes are computed before choosing any holdout config.
            for heldout in CITIES:
                training=[x for x in CITIES if x!=heldout]
                for cap,q in itertools.product(settings['tune_caps'],settings['tune_qs']):
                    variant=Variant(evsi_cap=int(cap),outage_prior=float(q))
                    cells=[]
                    for city,minute,profile,scenario,seed in itertools.product(
                        training,settings['train_minutes'],settings['profiles'],
                        settings['scenarios'],settings['train_seeds']):
                        cells.append(execute(city,minute,profile,scenario,seed,variant,
                                             ('adaptive_DRAV',),'TUNE',heldout))
                    frame=pd.concat(cells,ignore_index=True)
                    tuning.append(dict(heldout_city=heldout,train_cities=';'.join(training),
                        evsi_cap=cap,outage_prior=q,train_mean_regret=float(frame.regret.mean()),
                        train_n=len(frame)))
                    log(f'[TUNE] heldout={heldout} cap={cap} q={q} train_mean_regret={frame.regret.mean():.8f}')
            tune=pd.DataFrame(tuning)
            for heldout in CITIES:
                ix=tune[tune.heldout_city==heldout].copy()
                # Tie break is frozen reference: q=.08, cap=12; strictly train-only.
                ix['tie_distance']=(ix.evsi_cap-12).abs()/24+(ix.outage_prior-.08).abs()
                ix=ix.sort_values(['train_mean_regret','tie_distance','evsi_cap','outage_prior'])
                winner=ix.iloc[0]
                chosen[heldout]={'evsi_cap':int(winner.evsi_cap),'outage_prior':float(winner.outage_prior),
                                 'train_mean_regret':float(winner.train_mean_regret),
                                 'train_cities':winner.train_cities}
            tune.to_csv(tune_file,index=False)
            atomic_json(selected_file,chosen)
            log('[FROZEN] Leave-one-city-out selections committed BEFORE holdout evaluation')
    if phase=='TUNE':return {'mode':mode,'phase':phase,'selected':json.loads(selected_file.read_text())}
    if not selected_file.exists():raise RuntimeError('Run TUNE phase before TEST or SENS')
    chosen=json.loads(selected_file.read_text())
    if phase in ('ALL','TEST'):
        heldout_rows=[]
        for heldout in CITIES:
            v=Variant(evsi_cap=int(chosen[heldout]['evsi_cap']),
                      outage_prior=float(chosen[heldout]['outage_prior']))
            refs={'selected_adaptive':(v,('adaptive_DRAV',)),
                  'selected_static':(v,('static_DRAV',)),
                  'reference_adaptive':(DEFAULT,('adaptive_DRAV',)),
                  'reference_static':(DEFAULT,('static_DRAV',))}
            for minute,profile,scenario,seed in itertools.product(
                 settings['test_minutes'],settings['profiles'],settings['scenarios'],settings['test_seeds']):
                for label,(config_v,policies) in refs.items():
                    r=execute(heldout,minute,profile,scenario,seed,config_v,policies,'TEST',heldout)
                    r['arm']=label;r['heldout_city']=heldout
                    heldout_rows.append(r)
            log(f'[TEST] {heldout}: finished all heldout configurations')
        test=pd.concat(heldout_rows,ignore_index=True)
        key=['city','minutes','profile','scenario','seed','budget']
        assert not test.duplicated(key+['arm']).any()
        assert test.groupby(key)['truth_validity_sha256'].nunique().max()==1
        assert test.groupby(key)['geo_shift_sha256'].nunique().max()==1
        for field in ['truth_validity_sha256','geo_shift_sha256']:
            assert test.groupby(['city','profile','scenario','seed'])[field].nunique().max()==1
        test.to_csv(output/'WP2C_heldout_results.csv',index=False)
        a=test[test.arm=='selected_adaptive'][key+['regret']].rename(columns={'regret':'sel_adapt'})
        b=test[test.arm=='selected_static'][key+['regret']].rename(columns={'regret':'sel_static'})
        c=test[test.arm=='reference_adaptive'][key+['regret']].rename(columns={'regret':'ref_adapt'})
        d=test[test.arm=='reference_static'][key+['regret']].rename(columns={'regret':'ref_static'})
        paired=a.merge(b,on=key,validate='one_to_one').merge(c,on=key,validate='one_to_one').merge(d,on=key,validate='one_to_one')
        paired['gain_selected_vs_static']=paired.sel_static-paired.sel_adapt
        paired['gain_selected_vs_reference_adaptive']=paired.ref_adapt-paired.sel_adapt
        paired['gain_reference_vs_reference_static']=paired.ref_static-paired.ref_adapt
        paired.to_csv(output/'WP2C_heldout_paired.csv',index=False)
        summary=[]
        for metric in ['gain_selected_vs_static','gain_selected_vs_reference_adaptive','gain_reference_vs_reference_static']:
            scratch=paired[['seed',metric]].rename(columns={metric:'gain'})
            summary.append(seed_interval(scratch,metric))
        atomic_json(output/'WP2C_heldout_seed_statistics.json',summary)
        grouped=paired.groupby('city',as_index=False)[['sel_adapt','sel_static','ref_adapt','ref_static','gain_selected_vs_static','gain_selected_vs_reference_adaptive']].mean()
        grouped.to_csv(output/'WP2C_heldout_by_city.csv',index=False)
        grouped2=paired.groupby('scenario',as_index=False)[['sel_adapt','sel_static','ref_adapt','ref_static','gain_selected_vs_static','gain_selected_vs_reference_adaptive']].mean()
        grouped2.to_csv(output/'WP2C_heldout_by_scenario.csv',index=False)
    if phase in ('ALL','SENS') and settings['sens_enable']:
        sensitivity=[]
        chosen_variants = (sensitivity_variants()[:3] if mode=='SMOKE' else sensitivity_variants())
        for v in chosen_variants:
            for city,profile,scenario,seed in itertools.product(
                CITIES,settings['profiles'],settings['scenarios'],settings['sens_seeds']):
                r=execute(city,8,profile,scenario,seed,v,
                          ('adaptive_DRAV','static_DRAV'),'SENS','ALL')
                sensitivity.append(r)
            log(f'[SENS] {v.token()} {asdict(v)}')
        sens=pd.concat(sensitivity,ignore_index=True)
        assert sens.groupby(['city','profile','scenario','seed'])['truth_validity_sha256'].nunique().max()==1
        assert sens.groupby(['city','profile','scenario','seed'])['geo_shift_sha256'].nunique().max()==1
        sens.to_csv(output/'WP2C_sensitivity_results.csv',index=False)
        pair=paired_results(sens)
        pair.to_csv(output/'WP2C_sensitivity_paired.csv',index=False)
        measures=pair.groupby(['evsi_cap' ] if 'evsi_cap' in pair else ['variant_id'],as_index=False)['gain'].mean()
        # variant_id identifies all fixed changes; attach full parameter metadata.
        flags=sens[['variant_id','evsi_cap','outage_prior','prior_logit_shift',
                    'model_group_m','max_sites']].drop_duplicates()
        aggreg=pair.groupby('variant_id',as_index=False).agg(mean_gain=('gain','mean'),
                mean_adaptive_regret=('adaptive_regret','mean'),
                mean_static_regret=('comparator_regret','mean'),n_design_cells=('gain','size'),
                adaptive_wins=('gain',lambda x:int((x>1e-10).sum())),
                adaptive_losses=('gain',lambda x:int((x < -1e-10).sum())))
        aggreg=aggreg.merge(flags,on='variant_id',validate='one_to_one')
        aggreg.to_csv(output/'WP2C_sensitivity_summary.csv',index=False)
    # quick integrity descriptor; no false inference for pilot/development seeds.
    atomic_json(output/'run_summary.json',dict(mode=mode,completed_phase=phase,selected=chosen,
                 runtime_seconds=round(time.monotonic()-t_begin,2),
                 warning='Synthetic POI truth; fixed three 2.5km city AOIs; no field verification. '
                 'Transfer means zero-shot hyperparameter selection, not trained GeoAI transfer.'))
    # Seal deliverable output hashes (excluding mutable checkpoint files and source input).
    deliverables=[x for x in output.iterdir() if x.is_file() and x.name!='checksum_manifest.json']
    atomic_json(output/'checksum_manifest.json',{p.name:fingerprint(p) for p in sorted(deliverables)})
    return {'mode':mode,'phase':phase,'selected':chosen,'output':str(output)}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--wp1',required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',default='SMOKE',choices=['SMOKE','PILOT','FULL'])
    p.add_argument('--phase',default='ALL',choices=['ALL','TUNE','TEST','SENS'])
    args=p.parse_args()
    print(json.dumps(run_experiment(args.wp1,args.out,args.mode,args.phase),indent=2))
