from __future__ import annotations
import io, json, hashlib, zipfile, sys, math, collections
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ZIP=None
OUT=None

def check(c, what, report):
    report.append({'test':what,'pass':bool(c)})
    if not c: print('FAIL:',what)

def read(z,name):return pd.read_csv(io.BytesIO(z.read(name)))

def summarize():
 reports=[]; details={}
 with zipfile.ZipFile(ZIP) as z:
    names=set(z.namelist())
    main=json.loads(z.read('run_summary.json'))
    cfg=json.loads(z.read('run_config.json'))
    manifest=json.loads(z.read('checksum_manifest.json'))
    check(z.testzip() is None,'All zip entries have valid CRC',reports)
    # Integrity: all top-level data and 2160 block pair csv verified via block meta
    mismatch=[]
    for n,h in manifest.items():
        if n not in names or hashlib.sha256(z.read(n)).hexdigest()!=h: mismatch.append(n)
    check(len(mismatch)==0 and len(manifest)==16,f'Manifest hashes: {len(manifest)} entries',reports)
    details['manifest_mismatches']=mismatch
    blocks=[x for x in names if x.startswith('blocks/')]
    jnames=sorted([x for x in blocks if x.endswith('.json')]);cnames=[x for x in blocks if x.endswith('.csv') and not x.endswith('_steps.csv')];snames=[x for x in blocks if x.endswith('_steps.csv')]
    check(len(jnames)==2160 and len(cnames)==2160 and len(snames)==2160,'2160 block JSON+outcome+action triplets',reports)
    wrong=[];meta_pair={}
    for name in jnames:
        base=name[:-5]
        meta=json.loads(z.read(name))
        csvb=z.read(base+'.csv');stepsb=z.read(base+'_steps.csv')
        if hashlib.sha256(csvb).hexdigest()!=meta.get('data_sha256') or hashlib.sha256(stepsb).hexdigest()!=meta.get('steps_sha256') or meta.get('num_rows')!=28 or meta.get('num_steps')!=140:
            wrong.append(name)
        meta_pair[base]=meta
    check(len(wrong)==0,'All per-block data/steps SHA-256 and declared row counts',reports)
    details['block_mismatches']=wrong[:10]
    df=read(z,'WP2B2_all_runs.csv')
    af=read(z,'WP2B2_audit_actions.csv')
    check(len(df)==60480 and len(af)==302400,'60480 rows / 302400 audit actions',reports)
    keys=['city','minutes','profile','scenario','seed','policy','budget']
    akeys=['city','minutes','profile','scenario','seed','policy','step']
    check(not df.duplicated(keys).any() and not af.duplicated(akeys).any(),'No duplicate outcome/action keys',reports)
    check(not df.isna().any().any() and not af.isna().any().any(),'No missing values in main tables',reports)
    for k,vals in [('city',['Tashkent','Samarkand','Nukus']),('minutes',[5,8,10]),('budget',[0,5,10,20]),('profile',['observed_inventory','service_stress_0.35']),('scenario',['model_consistent','spatial_heavy','source_miscalibrated','label_geo_stress']),('seed',list(range(20270101,20270131)))]:
        check(set(df[k].unique())==set(vals),f'Expected {k} levels',reports)
    check(df.policy.nunique()==7 and af.policy.nunique()==7,'Seven algorithms',reports)
    pairedkey=['city','minutes','profile','scenario','seed']
    check(df.groupby(pairedkey+['policy']).budget.nunique().eq(4).all(),'4 budgets in each policy block',reports)
    check(af.groupby(pairedkey+['policy']).step.nunique().eq(20).all() and af.step.between(1,20).all(),'20 actions in each policy block',reports)
    check(df.groupby(['city','profile','scenario','seed'])[['truth_validity_sha256','geo_shift_sha256']].nunique().max().max()==1,'Cross-minute identical validity and geoshift truth',reports)
    check(df.groupby(pairedkey)[['truth_validity_sha256','geo_shift_sha256','oracle_loss','reach_sha256']].nunique().max().max()==1,'Within-block paired truth/oracle/reach',reports)
    check(np.allclose(df.true_loss-df.oracle_loss,df.regret,atol=1e-9,rtol=1e-8) and (df.regret>=-1e-10).all(),'Regret formula and nonnegativity',reports)
    check(not af.duplicated(pairedkey+['policy','audited_candidate']).any(),'No duplicate audited candidate per policy block',reports)
    # Verify that action sequence observations correspond to stated per-budget 'inspected_invalid'
    aa=af.copy();aa['bad']=(aa.observed_valid==0).astype(int);aa['bad_to_step']=aa.groupby(pairedkey+['policy']).bad.cumsum()
    sub=df[df.budget>0].merge(aa[['city','minutes','profile','scenario','seed','policy','step','bad_to_step']],left_on=pairedkey+['policy','budget'],right_on=pairedkey+['policy','step'],validate='one_to_one')
    check(len(sub)==45360 and sub.inspected_invalid.eq(sub.bad_to_step).all(),'Inspected-invalid counts match action logs at budgets 5/10/20',reports)
    # Strict pairing metadata in actions
    m=af.groupby(pairedkey)[['truth_validity_sha256','geo_shift_sha256','reach_sha256']].nunique()
    check(m.max().max()==1,'Action logs paired on truth and reach',reports)
    check(af.decision_changed.isin([0,1]).all() and af.observed_valid.isin([0,1]).all(),'Binary observation/decision change flags',reports)
    # Primary test independent from report
    primary=df[df.budget==10].pivot(index=pairedkey, columns='policy',values='regret').reset_index()
    primary['gain_static']=primary.static_DRAV-primary.adaptive_DRAV
    s=primary.groupby('seed',as_index=False).agg(mean_gain=('gain_static','mean'),cells=('gain_static','size'))
    check(len(s)==30 and s.cells.eq(72).all(),'30 seed-level means from 72 fixed design cells',reports)
    x=s.mean_gain.to_numpy();m=float(x.mean());sd=float(x.std(ddof=1));sem=sd/math.sqrt(len(x))
    tcrit=stats.t.ppf(.975,len(x)-1)
    ci=(m-tcrit*sem,m+tcrit*sem)
    tp=2*stats.t.sf(abs(m/sem),len(x)-1)
    # independent sign counts (exact p lower bound if all pos)
    wins=int((primary.gain_static>1e-10).sum());losses=int((primary.gain_static< -1e-10).sum());ties=int((abs(primary.gain_static)<=1e-10).sum())
    inf=read(z,'WP2B2R_confirmatory_contrasts.csv')
    sta=inf[inf.comparator=='static_DRAV'].iloc[0]
    check(np.allclose([m,*ci],[sta.mean_competitor_minus_adaptive,sta.ci95_t_lower,sta.ci95_t_upper],atol=1e-12),'Independent seed-level primary mean and t CI match supplied inference',reports)
    details['primary']={'mean_gain':m,'ci95_t':ci,'seed_sd':sd,'seed_min':float(x.min()),'seed_max':float(x.max()),'positive_seeds':int((x>1e-12).sum()),'negative_seeds':int((x<-1e-12).sum()),'zero_seeds':int((abs(x)<=1e-12).sum()),'t_two_sided_p':tp,'signflip_mc_p_reported':float(sta.two_sided_signflip_p),'wins_cells':wins,'losses_cells':losses,'ties_cells':ties,'n_cells':len(primary)}
    s.to_csv(OUT/'independent_seed_level_primary.csv',index=False)
    # Per-city, minute, profile, scenario; use only descriptive
    for col in ['city','minutes','profile','scenario']:
        agg=primary.groupby(col).agg(mean_gain=('gain_static','mean'),n_cells=('gain_static','size'),adaptive_mean=('adaptive_DRAV','mean'),static_mean=('static_DRAV','mean'),wins=('gain_static',lambda x:int((x>1e-10).sum())),losses=('gain_static',lambda x:int((x<-1e-10).sum())),ties=('gain_static',lambda x:int((abs(x)<=1e-10).sum()))).reset_index()
        agg.to_csv(OUT/f'independent_primary_by_{col}.csv',index=False)
        details[f'by_{col}']=agg.to_dict(orient='records')
    # all b10 methods mean
    mdf=df[df.budget==10].groupby('policy').regret.agg(['mean','median','count']).sort_values('mean').reset_index()
    mdf.to_csv(OUT/'independent_methods_budget10.csv',index=False)
    details['methods_b10']=mdf.to_dict('records')
    # operational metrics
    budget=df.groupby(['policy','budget']).agg(mean_regret=('regret','mean'),zero_share=('regret',lambda x:float((x<=1e-10).mean())),mean_coverage=('population_coverage','mean'),mean_gap=('quadrant_gap','mean')).reset_index()
    budget.to_csv(OUT/'independent_budget_metrics.csv',index=False)
    details['adaptive_budgets']=budget[budget.policy=='adaptive_DRAV'].to_dict('records')
    # report increases
    dfn=df.sort_values(pairedkey+['policy','budget']).copy()
    dfn['delta']=dfn.groupby(pairedkey+['policy']).regret.diff()
    increased=dfn[dfn.delta>1e-10]
    check(len(increased)==int(main['confirmatory']['n_nonmonotonic_case_budget_transitions']),'Nonmonotonic regret transition count',reports)
    details['nonmonotonic_total']=len(increased)
    details['nonmonotonic_by_policy']=increased.policy.value_counts().to_dict()
    # supplemental: verify contrast relative scaling
    am=float(mdf.loc[mdf.policy=='adaptive_DRAV','mean'].iloc[0]);st=float(mdf.loc[mdf.policy=='static_DRAV','mean'].iloc[0])
    details['relative_reduction_vs_static']=(st-am)/st
    # Check zip config hashes of source scripts
    hfunc=lambda x:hashlib.sha256(z.read(x)).hexdigest()
    details['config_source_sha256']=cfg.get('source_sha256')
    details['zip_snapshot_drab2_sha256']=hfunc('source_snapshot/drav_b2.py')
    details['config_analysis_sha256']=cfg.get('analysis_sha256')
    details['zip_snapshot_analysis_sha256']=hfunc('source_snapshot/confirmatory_stats.py')
    details['config_protocol_sha256']=cfg.get('protocol_sha256')
    details['zip_snapshot_protocol_sha256']=hfunc('source_snapshot/FROZEN_CONFIRMATORY_PROTOCOL_v1_2.md')
    check(details['config_source_sha256']==details['zip_snapshot_drab2_sha256'],'Snapshot DRAV code hash matches configuration',reports)
    check(details['config_analysis_sha256']==details['zip_snapshot_analysis_sha256'],'Snapshot confirmatory stats hash matches configuration',reports)
    check(details['config_protocol_sha256']==details['zip_snapshot_protocol_sha256'],'Snapshot frozen protocol hash matches configuration',reports)
 details['checks']=reports
 details['pass_count']=sum(r['pass'] for r in reports)
 details['check_count']=len(reports)
 (OUT/'independent_audit_summary.json').write_text(json.dumps(details,indent=2,ensure_ascii=False,default=float))
 pd.DataFrame(reports).to_csv(OUT/'integrity_checks.csv',index=False)
 print(json.dumps({k:v for k,v in details.items() if k in ['primary','methods_b10','relative_reduction_vs_static','nonmonotonic_total','nonmonotonic_by_policy','pass_count','check_count','by_city','by_minutes','by_scenario','by_profile']},indent=2,ensure_ascii=False,default=float))
 print('failed checks:',[r for r in reports if not r['pass']])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Audit deposited confirmatory archive; no simulation rerun.')
    root=Path(__file__).resolve().parents[1]
    p.add_argument('--zip',type=Path,default=root/'results/confirmatory_full/DRAV15_WP2_B2_R_EVIDENCE_v1_2_FULL.zip')
    p.add_argument('--out',type=Path,default=root/'reruns/confirmatory_audit')
    args=p.parse_args(); ZIP=args.zip; OUT=args.out; OUT.mkdir(parents=True,exist_ok=True)
    summarize()
    report=json.loads((OUT/'independent_audit_summary.json').read_text())
    sys.exit(0 if report['pass_count']==report['check_count'] else 1)
