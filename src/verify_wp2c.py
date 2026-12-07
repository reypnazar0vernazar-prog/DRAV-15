"""Independent WP2-C outputs + checkpoint verifier; no original policy calls."""
from pathlib import Path
import argparse,json,hashlib
import pandas as pd
import numpy as np
from wp2a_core import fingerprint
from wp2c_engine import mode_settings, CITIES,WP1_SHA


def verify(folder,require_phases=('TUNE','TEST','SENS')):
    root=Path(folder)
    cfg=json.loads((root/'run_config.json').read_text())
    mode=cfg['mode'];settings=mode_settings(mode)
    assert cfg['wp1_sha256']==WP1_SHA
    assert cfg['settings']==json.loads(json.dumps(settings))
    checks=[]
    chosen=json.loads((root/'selected_hyperparameters.json').read_text())
    tuning=pd.read_csv(root/'WP2C_tuning.csv')
    assert set(chosen)==set(CITIES)
    for heldout in CITIES:
        x=tuning[tuning.heldout_city==heldout]
        assert len(x)==len(settings['tune_caps'])*len(settings['tune_qs'])
        assert all(heldout not in str(s).split(';') for s in x.train_cities)
        winner=chosen[heldout]
        matching=x[(x.evsi_cap==winner['evsi_cap']) & (x.outage_prior==winner['outage_prior'])]
        assert len(matching)==1
        assert abs(matching.iloc[0].train_mean_regret-x.train_mean_regret.min())<1e-12
    checks.append(('LOCO selected exclusively on other cities',True))
    for path in sorted((root/'checkpoints').rglob('*.json')):
        record=json.loads(path.read_text()); payload=record['body']
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,default=float,allow_nan=False).encode()).hexdigest()
        if digest!=record['sha256']: raise AssertionError('Corrupt checkpoint: '+str(path))
        if payload['provenance']['city']!=payload['rows'][0]['city']:
            raise AssertionError('Checkpoint key mismatch')
    # Confirm no held-out city enters its own training, and no TEST arm was evaluated on training seeds.
    for path in sorted((root/'checkpoints').rglob('*.json')):
        entry=json.loads(path.read_text())['body']['provenance']
        if entry['stage']=='TUNE':
            assert entry['city']!=entry['fold'] and int(entry['seed']) in settings['train_seeds']
        if entry['stage']=='TEST':
            assert entry['city']==entry['fold'] and int(entry['seed']) in settings['test_seeds']
        if entry['stage']=='SENS':
            assert int(entry['seed']) in settings['sens_seeds']
    checks.append(('All checkpoints sealed and holdout leakage prevented',True))
    if 'TEST' in require_phases:
        a=pd.read_csv(root/'WP2C_heldout_results.csv')
        keys=['city','minutes','profile','scenario','seed']
        expected=len(CITIES)*len(settings['test_seeds'])*len(settings['test_minutes'])*len(settings['profiles'])*len(settings['scenarios'])*4
        assert len(a)==expected,(len(a),expected)
        assert not a.duplicated(keys+['arm']).any()
        assert sorted(a.seed.unique())==sorted(settings['test_seeds'])
        assert set(a.arm)=={'selected_adaptive','selected_static','reference_adaptive','reference_static'}
        assert a.groupby(keys)['truth_validity_sha256'].nunique().max()==1
        assert a.groupby(keys)['geo_shift_sha256'].nunique().max()==1
        for col in ['truth_validity_sha256','geo_shift_sha256']:
            assert a.groupby(['city','profile','scenario','seed'])[col].nunique().max()==1
        assert np.allclose(a.actual_loss-a.oracle_loss,a.regret,atol=1e-9)
        assert (a.regret>=-1e-9).all()
        paired=pd.read_csv(root/'WP2C_heldout_paired.csv')
        assert len(paired)*4==len(a)
        assert np.allclose(paired.sel_static-paired.sel_adapt,paired.gain_selected_vs_static,atol=1e-12)
        checks.append(('Holdout all arms, independent seed and truth paired',True))
    if 'SENS' in require_phases:
        b=pd.read_csv(root/'WP2C_sensitivity_results.csv')
        nvars=3 if mode=='SMOKE' else 11
        expected=len(CITIES)*len(settings['sens_seeds'])*len(settings['profiles'])*len(settings['scenarios'])*nvars*2
        assert len(b)==expected,(len(b),expected)
        assert b.variant_id.nunique()==nvars
        assert b.groupby(['city','profile','scenario','seed'])['truth_validity_sha256'].nunique().max()==1
        assert b.groupby(['city','profile','scenario','seed'])['geo_shift_sha256'].nunique().max()==1
        assert (b.regret>=-1e-9).all()
        checks.append(('All sensitivity variants paired to frozen truth',True))
    cpath=root/'checksum_manifest.json'
    if cpath.exists():
        manifest=json.loads(cpath.read_text())
        for name,d in manifest.items():
            if fingerprint(root/name)!=d:raise AssertionError('Checksum mismatch '+name)
        checks.append(('All flat artifact hashes verified',True))
    return {'status':'PASS','mode':mode,'checks':checks,
            'checkpoint_files':len(list((root/'checkpoints').rglob('*.json')))}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    args=parser.parse_args();print(json.dumps(verify(args.out),indent=2))
