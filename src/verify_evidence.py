"""Independent WP2-B2-R v1.2 evidence verification.

Checks cardinality, checksums, policy pairing and cross-threshold common truth.
Does not make claims about ground truth realism or external reproducibility.
"""
from __future__ import annotations
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()


def verify(folder):
    p=Path(folder)
    cfg=json.loads((p/'run_config.json').read_text())
    root_hash=json.loads((p/'checksum_manifest.json').read_text())
    for f,h in root_hash.items():
        if not (p/f).exists() or sha256(p/f)!=h:raise AssertionError(f'ROOT HASH FAIL: {f}')
    n=cfg['seeds']*len(cfg['cities'])*len(cfg['minutes'])*len(cfg['profiles'])*len(cfg['scenarios'])
    expected_data=n*len(cfg['policies'])*len(cfg['budgets'])
    expected_actions=n*len(cfg['policies'])*max(cfg['budgets'])
    meta=list((p/'blocks').glob('*.json'))
    if len(meta)!=n:raise AssertionError(f'Blocks expected {n}, found {len(meta)}')
    for f in meta:
        m=json.loads(f.read_text());data=f.with_suffix('.csv');steps=f.with_name(f.stem+'_steps.csv')
        if not (data.exists() and steps.exists()):raise AssertionError('Missing block CSV '+f.name)
        if sha256(data)!=m['data_sha256'] or sha256(steps)!=m['steps_sha256']:
            raise AssertionError('Block checksum mismatch '+f.name)
        if m['num_rows']!=len(cfg['policies'])*len(cfg['budgets']):raise AssertionError('Block rows fail')
        if m['num_steps']!=len(cfg['policies'])*max(cfg['budgets']):raise AssertionError('Block actions fail')
    d=pd.read_csv(p/'WP2B2_all_runs.csv');a=pd.read_csv(p/'WP2B2_audit_actions.csv')
    if len(d)!=expected_data or len(a)!=expected_actions:raise AssertionError('Cardinality fail')
    k=['city','minutes','profile','scenario','seed','policy','budget']
    if d.duplicated(k).any():raise AssertionError('Duplicate run key')
    if a.duplicated(k[:-1]+['step']).any():raise AssertionError('Duplicate action step')
    for c in ['truth_validity_sha256','geo_shift_sha256']:
        if d.groupby(['city','profile','scenario','seed'])[c].nunique().max()!=1:
            raise AssertionError(f'Cross-threshold truth mismatch {c}')
    if d.groupby(['city','minutes','profile','scenario','seed'])['reach_sha256'].nunique().max()!=1:
        raise AssertionError('Realized reach not paired across policies')
    if a.duplicated(['city','minutes','profile','scenario','seed','policy','audited_candidate']).any():
        raise AssertionError('POI audited twice')
    if np.any(d.regret<-1e-10) or not np.allclose(d.true_loss-d.oracle_loss,d.regret,atol=1e-8):
        raise AssertionError('Regret identity fail')
    seed_values=sorted(map(int,d.seed.unique()))
    if seed_values!=list(range(cfg['seed_start'],cfg['seed_start']+cfg['seeds'])):
        raise AssertionError('Seed identity mismatch')
    return {'status':'PASS','blocks':int(n),'rows':int(len(d)),'actions':int(len(a)),
            'truth_and_geoshift_matched_across_thresholds':True,'seed_start':cfg['seed_start'],
            'seeds':cfg['seeds'],'manifest_files_verified':len(root_hash),
            'source_hashes_in_config':{'wp1':cfg['wp1_sha256'],'source':cfg['source_sha256'],
                                      'analysis':cfg['analysis_sha256'],'protocol':cfg['protocol_sha256']}}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--results',required=True)
    a=ap.parse_args();print(json.dumps(verify(a.results),indent=2))
