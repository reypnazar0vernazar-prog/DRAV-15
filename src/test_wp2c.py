from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from wp2a_core import audit_poi, fingerprint
from drav_b2 import setup_problem, run_block
from wp2c_engine import (DEFAULT, Variant, evaluate_variant, paired_results,
                         seed_interval, mode_settings, sensitivity_variants,
                         _safe_record, _restore_record, WP1_SHA)

ROOT=Path(__file__).parent
WP1=Path('/mnt/data/DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip')


def test_frozen_input_checksum():
    if WP1.is_file():assert fingerprint(WP1)==WP1_SHA


def test_seed_nonoverlap():
    for mode in ('SMOKE','PILOT','FULL'):
        d=mode_settings(mode)
        assert not(set(d['train_seeds']) & set(d['test_seeds']))
        assert not(set(d['train_seeds']) & set(d['sens_seeds']))
        assert not(set(d['test_seeds']) & set(d['sens_seeds']))
    assert len(sensitivity_variants())==11


def test_variant_frozen_token():
    assert DEFAULT.token()==Variant().token()
    assert DEFAULT.token()!=Variant(evsi_cap=4).token()
    with pytest.raises(AssertionError):Variant(outage_prior=0).validate()


def test_reference_equivalence_samarkand():
    if not (ROOT/'scratch_inputs'/'Samarkand').exists():pytest.skip('No extracted WP1')
    city=audit_poi(ROOT/'scratch_inputs'/'Samarkand','Samarkand')
    p=setup_problem(city,8,'observed_inventory',20261001,max_sites=80)
    old,_,_=run_block(p,'source_miscalibrated',20280101,budgets=(0,10),evsi_cap=12,
                      policies=('adaptive_DRAV','static_DRAV'))
    new=evaluate_variant(p,'source_miscalibrated',20280101,DEFAULT)
    old=old[old.budget==10].sort_values('policy').reset_index(drop=True)
    new=new.sort_values('policy').reset_index(drop=True)
    assert old.policy.tolist()==new.policy.tolist()
    np.testing.assert_allclose(old.regret,new.regret,rtol=0,atol=1e-12)
    np.testing.assert_allclose(old.oracle_loss,new.oracle_loss,rtol=0,atol=1e-12)
    assert old.truth_validity_sha256.tolist()==new.truth_validity_sha256.tolist()


def test_truth_invariance_to_posterior():
    if not (ROOT/'scratch_inputs'/'Samarkand').exists():pytest.skip('No extracted WP1')
    city=audit_poi(ROOT/'scratch_inputs'/'Samarkand','Samarkand')
    p=setup_problem(city,8,'observed_inventory',20261001,max_sites=40)
    out=pd.concat([
        evaluate_variant(p,'label_geo_stress',20280102,Variant(max_sites=40,model_group_m=g,prior_logit_shift=shift,evsi_cap=4),policies=('adaptive_DRAV',),budget=3)
        for g,shift in [(400,-.6),(800,0),(1200,.6)]],ignore_index=True)
    assert out.truth_validity_sha256.nunique()==1
    assert out.geo_shift_sha256.nunique()==1


def test_checkpoint_rejects_corruption(tmp_path):
    p=tmp_path/'block.json'; provenance={'one':1,'two':['a']}
    df=pd.DataFrame([dict(city='Nukus',regret=0.12)])
    _safe_record(p,df,provenance)
    restored=_restore_record(p,provenance)
    assert restored.regret.iloc[0]==pytest.approx(.12)
    with pytest.raises(RuntimeError):_restore_record(p,{'one':2})
    v=json.loads(p.read_text());v['body']['rows'][0]['regret']=0.0;p.write_text(json.dumps(v))
    with pytest.raises(RuntimeError):_restore_record(p,provenance)


def test_paired_seed_unit():
    cells=[]
    for s in (1,2,3):
        for city in ['Tashkent','Nukus']:
            for p,reg in [('adaptive_DRAV',.1),('static_DRAV',.15+.01*s)]:
                cells.append(dict(city=city,minutes=8,profile='a',scenario='x',seed=s,
                                  variant_id='q',budget=10,policy=p,regret=reg))
    paired=paired_results(pd.DataFrame(cells))
    res=seed_interval(paired,'unit',bootstrap=100,signflips=99)
    assert res['seeds']==3 and res['mean_gain']>0


def test_cross_threshold_truth_is_frozen():
    if not (ROOT/'scratch_inputs'/'Samarkand').exists():pytest.skip('No extracted WP1')
    from drav_b2 import frozen_truth_fixture
    city=audit_poi(ROOT/'scratch_inputs'/'Samarkand','Samarkand')
    samples=[]
    for minute in (5,8,10):
        prob=setup_problem(city,minute,'observed_inventory',20261001,max_sites=40)
        validity,failed,delta,digest,geo=frozen_truth_fixture(prob,'label_geo_stress',20281003)
        samples.append((digest,geo,validity.sum()))
    assert len(set(samples))==1


def test_site_cohort_changes_oracle_not_truth():
    if not (ROOT/'scratch_inputs'/'Samarkand').exists():pytest.skip('No extracted WP1')
    city=audit_poi(ROOT/'scratch_inputs'/'Samarkand','Samarkand')
    a=setup_problem(city,8,'observed_inventory',20261001,max_sites=40)
    b=setup_problem(city,8,'observed_inventory',20261001,max_sites=80)
    from drav_b2 import frozen_truth_fixture
    ta=frozen_truth_fixture(a,'spatial_heavy',20281004)
    tb=frozen_truth_fixture(b,'spatial_heavy',20281004)
    assert ta[3]==tb[3] and ta[4]==tb[4]
    assert len(a['sites'])==40 and len(b['sites'])==80
