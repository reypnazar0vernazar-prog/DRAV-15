from pathlib import Path
import sys, json, hashlib, zipfile, tempfile
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1] if Path(__file__).parent.name=='validation' else Path.cwd()
sys.path.insert(0,str(ROOT/'src'))
from wp2a_core import extract_inputs,audit_poi
from drav_b2 import setup_problem
from wp2c_engine import Variant,evaluate_variant

def main(p):
    p=Path(p)
    expected=json.loads((ROOT/'results/transfer_full/run_config.json').read_text())['wp1_sha256']
    sha=hashlib.sha256(p.read_bytes()).hexdigest(); assert sha==expected
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        members={i.filename:{'bytes':i.file_size,'sha256':hashlib.sha256(z.read(i.filename)).hexdigest()} for i in z.infolist() if not i.is_dir()}
    df=pd.read_csv(ROOT/'results/transfer_full/WP2C_heldout_results.csv'); results=[]
    with tempfile.TemporaryDirectory() as tmp:
        inputs=extract_inputs(p,tmp)
        for city in ('Tashkent','Samarkand','Nukus'):
            row=df[(df.city==city)&(df.arm=='selected_adaptive')].iloc[0]
            variant=Variant(int(row.evsi_cap),float(row.outage_prior),float(row.prior_logit_shift),int(row.model_group_m),int(row.max_sites))
            ref=df[(df.city==city)&(df.minutes==row.minutes)&(df.profile==row.profile)&(df.scenario==row.scenario)&(df.seed==row.seed)&(df.arm.isin(['selected_adaptive','selected_static']))].set_index('policy').sort_index()
            c=audit_poi(inputs/city,city)
            prob=setup_problem(c,int(row.minutes),row.profile,instance_seed=20261001,max_sites=variant.max_sites)
            got=evaluate_variant(prob,row.scenario,int(row.seed),variant).set_index('policy').sort_index()
            nums=['regret','actual_loss','oracle_loss','posterior_loss']; hashes=['variant_id','truth_validity_sha256','geo_shift_sha256','reach_sha256','audited_sequence_digest']; ints=['candidate_sites','n_poi','truth_failed_groups','decision_changes']
            numeric={k:float(np.max(np.abs(got[k]-ref[k]))) for k in nums}; matches={k:bool((got[k]==ref[k]).all()) for k in hashes+ints}
            results.append({'city':city,'minutes':int(row.minutes),'seed':int(row.seed),'scenario':row.scenario,'profile':row.profile,'policies':list(got.index),'numeric_max_abs_difference':numeric,'exact_matches':matches,'status':'PASS' if max(numeric.values())<=1e-12 and all(matches.values()) else 'FAIL'})
    print(json.dumps({'status':'PASS' if all(r['status']=='PASS' for r in results) else 'FAIL','archive_sha256':sha,'archive_member_count':len(members),'required_inputs_count':12,'replays':results,'members':members,'scope':'Three selected heldout cells, two policies each; excludes wall-clock runtime; not a full rerun.'},indent=2))
    if not all(r['status']=='PASS' for r in results):sys.exit(1)
if __name__=='__main__': main(sys.argv[1])
