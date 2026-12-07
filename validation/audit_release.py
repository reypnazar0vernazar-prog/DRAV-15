"""Audit deposited outputs. Does not rerun original simulations."""
from pathlib import Path
import sys, json, hashlib, zipfile, collections
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from verify_wp2c import verify
from confirmatory_stats import _paired_test
R=ROOT/'results'; T=R/'transfer_full'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    c=json.loads((T/'run_config.json').read_text())
    for n in ('drav_b2.py','wp2a_core.py','wp2c_engine.py','WP2_C_PROTOCOL_v1_0.md'):
        assert digest(ROOT/'src'/n)==c['source_sha256'][n], n
    # Original verifier checks flat outputs; checkpoint archive separately verified below.
    flat=verify(T)
    counts=collections.Counter()
    with zipfile.ZipFile(T/'checkpoints.zip') as z:
        assert z.testzip() is None
        for n in z.namelist():
            record=json.loads(z.read(n)); body=record['body']; p=body['provenance']; stage=p['stage']
            assert hashlib.sha256(json.dumps(body,sort_keys=True,default=float,allow_nan=False).encode()).hexdigest()==record['sha256']
            assert p['city']==body['rows'][0]['city']
            counts[stage]+=1
            if stage=='TUNE': assert p['city']!=p['fold'] and int(p['seed']) in c['settings']['train_seeds']
            if stage=='TEST': assert p['city']==p['fold'] and int(p['seed']) in c['settings']['test_seeds']
            if stage=='SENS': assert int(p['seed']) in c['settings']['sens_seeds']
    assert counts=={'TUNE':2592,'TEST':8640,'SENS':1584}
    a=pd.read_csv(R/'confirmatory_paired_seed_effects.csv'); m=pd.read_csv(R/'confirmatory_policy_means_budget10.csv').set_index('policy')
    assert len(a)==30 and set(a.seed)==set(range(20270101,20270131)) and (a.cells==72).all()
    y=a.mean_gain.to_numpy(); am=float(m.loc['adaptive_DRAV','mean']); sm=float(m.loc['static_DRAV','mean'])
    assert np.isclose(y.mean(),sm-am,atol=1e-12,rtol=0)
    t=_paired_test(y,'static_DRAV')
    assert np.isclose(100*(sm-am)/sm,23.00,atol=.01)
    raw=pd.read_csv(T/'WP2C_heldout_results.csv'); keys=['city','minutes','profile','scenario','seed','budget']
    h=raw.pivot(index=keys,columns='arm',values='regret'); g=h.selected_static-h.selected_adaptive
    hseed=g.groupby(level='seed').mean(); ci=stats.t.interval(.95,len(hseed)-1,loc=hseed.mean(),scale=stats.sem(hseed))
    assert len(h)==2160 and len(hseed)==30
    rel=100*g.mean()/h.selected_static.mean(); assert np.isclose(rel,28.35,atol=.01)
    paired=pd.read_csv(T/'WP2C_heldout_paired.csv').set_index(keys).sort_index()
    for col,arm in [('sel_adapt','selected_adaptive'),('sel_static','selected_static'),('ref_adapt','reference_adaptive'),('ref_static','reference_static')]:
        np.testing.assert_allclose(paired[col],h.sort_index()[arm],rtol=0,atol=1e-12)
    sr=pd.read_csv(T/'WP2C_sensitivity_results.csv'); sk=keys+['variant_id']; s=sr.pivot(index=sk,columns='policy',values='regret'); sg=(s.static_DRAV-s.adaptive_DRAV).groupby(level='variant_id').mean(); assert len(sg)==11 and (sg>0).all()
    np.testing.assert_allclose(sg.sort_index(),pd.read_csv(T/'WP2C_sensitivity_summary.csv').set_index('variant_id').mean_gain.sort_index(),atol=1e-12,rtol=0)
    report={'status':'PASS for deposited output checks only','transfer_source_and_protocol_hashes_match':4,'transfer_flat_manifest_files':len(json.loads((T/'checksum_manifest.json').read_text())),'checkpoints':dict(counts),'confirmatory_summary_only':{'adaptive':am,'static':sm,'relative_reduction_percent':100*(sm-am)/sm,'seed_mean_gain':float(y.mean()),'positive_seeds':int((y>0).sum()),'seed_inference':t},'heldout_raw':{'rows':len(raw),'paired_conditions':len(h),'adaptive':float(h.selected_adaptive.mean()),'static':float(h.selected_static.mean()),'relative_reduction_percent':float(rel),'ci95':list(ci),'mean_runtime_by_arm':raw.groupby('arm').runtime_seconds.mean().to_dict()},'sensitivity_raw':{'rows':len(sr),'variants':len(sg),'positive_mean_gains':int((sg>0).sum())},'limitations':['Frozen WP1 recovered privately; not distributed in candidate; strict replay discrepancies unresolved','Confirmatory full audit is separate: validation/audit_confirmatory.py','No end-to-end rerun or public release validation']}
    print(json.dumps(report,indent=2,default=float))
if __name__=='__main__': main()
