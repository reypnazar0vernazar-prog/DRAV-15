"""DRAV-15 WP2-B2-R v1.2 | corrected confirmatory synthetic benchmark.

Real WP1 geography is used; all POI correctness labels, uncertainty mechanisms,
facility sites, and service stress conditions are *SYNTHETIC*. This is not
validated POI accuracy or an empirical urban equity study.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from wp2a_core import audit_poi, extract_inputs, fingerprint, atomic_json

VERSION = "DRAV15_WP2_B2_R_v1.2_2026-11-11"
FULL_SEED_START = 20270101   # 30 untouched seeds 20270101..20270130; do not use in precheck
PILOT_SEEDS = set(range(20261110, 20261114))
SCENARIOS = ("model_consistent", "spatial_heavy", "source_miscalibrated", "label_geo_stress")
PROFILES = ("observed_inventory", "service_stress_0.35")
POLICIES = ("random", "adaptive_entropy", "source_disagreement", "spatial_stratified",
            "marginal_coverage", "static_DRAV", "adaptive_DRAV")


def stable_seed(*items):
    s = json.dumps(items, sort_keys=True, default=str).encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], 'little')


def safe_csv(path: Path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


class ExactPairSolver:
    """Exact k=2 minimizer over a frozen, discrete set of hypothetical sites."""
    def __init__(self, B, max_sites=80):
        B = np.asarray(B, dtype=bool)
        if B.ndim != 2 or B.shape[0] < 2:
            raise ValueError('Need at least 2 candidate sites')
        if B.shape[0] > max_sites:
            raise ValueError('Site cap exceeded; select before constructing solver')
        self.B = B
        self.i, self.j = np.triu_indices(B.shape[0], k=1)
        self.uncovered = np.asarray(~(B[self.i] | B[self.j]), dtype=np.float64)

    def solve(self, weighted_residual):
        x = np.asarray(weighted_residual, np.float64)
        vals = self.uncovered @ x
        ix = int(np.argmin(vals))
        return (int(self.i[ix]), int(self.j[ix])), float(vals[ix])

    def site_reach(self, pair):
        return self.B[pair[0]] | self.B[pair[1]]


def select_site_nodes(city, radius_sites=80):
    """Deterministic spatially spread subset of population-bin graph nodes."""
    d = city['demand']
    nodes = np.asarray(city['demand_nodes'])
    unique, first_ix = np.unique(nodes, return_index=True)
    pts = d[['x','y']].to_numpy()[first_ix]
    if len(unique) <= radius_sites:
        return unique
    # Farthest-first coreset with a population-weighted anchor; no truth labels.
    weights = d['pop'].to_numpy()[first_ix]
    chosen = [int(np.argmax(weights))]
    nearest = np.sum((pts - pts[chosen[0]])**2, axis=1)
    for _ in range(radius_sites - 1):
        ix = int(np.argmax(nearest))
        chosen.append(ix)
        nearest = np.minimum(nearest, np.sum((pts - pts[ix])**2, axis=1))
    return unique[chosen]


def grid_groups(points, size_m=800):
    xy = np.asarray(points, float)
    # City-specific local origin, fixed for every strategy and truth scenario.
    idx = np.floor((xy - xy.min(axis=0)) / size_m).astype(int)
    _, rev = np.unique(idx, axis=0, return_inverse=True)
    return rev


class GroupOutagePosterior:
    """Exact conditioning in a simplified grouped-outage / Bernoulli mixture.

    Latent H_g ~ Bernoulli(outage_prior) independently across groups. When H_g=1,
    every candidate POI in that group is invalid; when H_g=0, POIs are valid
    independently with source-specific *assumed*, uncalibrated p_base[i].
    Audit returns a binary validity observation; unobserved probabilities within
    the same group update analytically. Group-independence and no missing-both
    POIs are assumptions, not validated ground truth.
    """
    def __init__(self, p_base, group, A, outage_prior=0.08, observed=None):
        self.p_base = np.asarray(p_base, float)
        self.group = np.asarray(group, int)
        self.A = np.asarray(A, bool)
        if len(self.p_base) != len(self.group) or len(self.p_base) != len(self.A):
            raise ValueError('Candidate count mismatch')
        if not (0 < outage_prior < 1):
            raise ValueError('outage_prior must be in (0,1)')
        if not np.all((self.p_base > 0) & (self.p_base < 1)):
            raise ValueError('Expected 0<p_base<1')
        self.q0 = float(outage_prior)
        self.observed = (np.full(len(self.p_base), -1, dtype=np.int8)
                         if observed is None else np.asarray(observed, np.int8).copy())
        if not np.isin(self.observed, [-1, 0, 1]).all():
            raise ValueError('observed must be -1, 0, 1')
        self.gindices = [np.where(self.group == g)[0] for g in np.unique(self.group)]

    def copy(self):
        return GroupOutagePosterior(self.p_base, self.group, self.A, self.q0, self.observed)

    def record(self, i, outcome):
        if self.observed[i] != -1:
            raise ValueError('Cannot audit a previously verified record')
        if outcome not in (0, 1):
            raise ValueError('Binary outcome only')
        self.observed[i] = outcome

    def group_outage_posterior(self, ix):
        y = self.observed[ix]
        if np.any(y == 1):
            return 0.0
        neg = ix[y == 0]
        log_like = float(np.log1p(-self.p_base[neg]).sum()) if len(neg) else 0.
        like = float(np.exp(log_like))
        den = self.q0 + (1-self.q0)*like
        return self.q0 / den

    def marginal_probabilities(self):
        p = np.zeros(len(self.p_base), dtype=float)
        for ix in self.gindices:
            q = self.group_outage_posterior(ix)
            p[ix] = (1-q)*self.p_base[ix]
        seen = self.observed != -1
        p[seen] = self.observed[seen]
        return p

    def residual(self):
        """Posterior probability no valid mapped POI covers each demand bin."""
        d = self.A.shape[1]
        out = np.ones(d, dtype=float)
        for ix in self.gindices:
            y = self.observed[ix]
            a = self.A[ix]
            confirmed = a[y == 1]
            if len(confirmed) and confirmed.any():
                covered = confirmed.any(axis=0)
            else:
                covered = np.zeros(d, dtype=bool)
            unknown = a[y == -1]
            if len(unknown):
                pp = self.p_base[ix[y == -1]]
                none_if_operational = np.exp((np.log1p(-pp)[:, None] * unknown).sum(axis=0))
            else:
                none_if_operational = np.ones(d)
            q = self.group_outage_posterior(ix)
            group_none = q + (1-q)*none_if_operational
            group_none[covered] = 0.
            out *= group_none
        return out


def audit_one_step_scores(post, solver, w, cap=12):
    """Adaptive myopic Bayes EVSI over a screened shortlist.

    The value itself is exact given the (simplified) posterior and exact discrete
    k=2 solver; screening top-'cap' records is heuristic. Recalculated after
    *every* observation. No truth values are used for scoring.
    """
    p = post.marginal_probabilities()
    r = post.residual()
    _, before = solver.solve(w*r)
    eligible = np.flatnonzero(post.observed < 0)
    scores = np.full(len(p), -np.inf, dtype=float)
    influence = np.zeros(len(p), dtype=float)
    if len(eligible) == 0:
        return scores, influence
    influence[eligible] = (post.A[eligible].astype(float) @ (w*r)) * p[eligible] * (1-p[eligible])
    selected = eligible[np.argsort(-influence[eligible], kind='stable')[:cap]]
    for i in selected:
        yes = post.copy(); yes.record(int(i), 1)
        no = post.copy(); no.record(int(i), 0)
        _, ly = solver.solve(w*yes.residual())
        _, ln = solver.solve(w*no.residual())
        # The current optimizer has no action beyond choosing sites; the EVSI is
        # before - E[posterior optimized expected risk], >=0 in exact arithmetic.
        ev = before - (p[i]*ly + (1-p[i])*ln)
        scores[i] = max(0., float(ev))
    return scores, influence


def conditional_truth(p_base, groups, scenario, rng, model_outage=.08):
    n = len(p_base)
    if scenario == 'model_consistent':
        group_fail = .08
        actual_p = p_base.copy()
        flip_prob = 0.
    elif scenario == 'spatial_heavy':
        group_fail = .27
        actual_p = p_base.copy()
        flip_prob = 0.
    elif scenario == 'source_miscalibrated':
        group_fail = .10
        actual_p = np.clip(p_base - np.where(p_base>.9,.05,np.where(p_base>.8,.19,.29)),.03,.98)
        flip_prob = 0.
    elif scenario == 'label_geo_stress':
        group_fail = .13
        actual_p = np.clip(p_base-.05,.03,.98)
        flip_prob = .11   # invalidity due to synthetic label/category error
    else:
        raise ValueError('Unknown scenario')
    outages = rng.random(int(groups.max())+1) < group_fail
    truth = ((rng.random(n) < actual_p) & (~outages[groups]))
    if flip_prob:
        truth &= rng.random(n) >= flip_prob
    return truth.astype(np.int8), int(outages.sum())


def scenario_reach(A, original_dist, poi_xy, demand_xy, limit_m, scenario, rng=None, delta_xy=None):
    if scenario != 'label_geo_stress':
        return A
    # First-order Euclidean correction to *network distance*, not a rerouted
    # network and not measured location error; sensitivity stress only.
    if delta_xy is None:
        if rng is None: raise ValueError("Provide rng or pre-frozen delta_xy")
        delta = rng.normal(0, 65., size=poi_xy.shape)
    else:
        delta = np.asarray(delta_xy, float)
        if delta.shape != poi_xy.shape: raise ValueError("Incorrect geolocation perturbation dimensions")
    dst = np.linalg.norm(poi_xy[:, None, :] - demand_xy[None,:,:], axis=2)
    shifted = np.linalg.norm((poi_xy+delta)[:, None, :] - demand_xy[None,:,:], axis=2)
    corrected = np.maximum(0., original_dist + np.clip(shifted-dst,-140.,140.))
    return corrected <= limit_m


def choose_policy(policy, post, solver, w, rng, site_history, source_mismatch,
                  group_audited_counts, static_rank, evsi_cap):
    eligible = np.flatnonzero(post.observed < 0)
    if len(eligible) == 0: return -1
    p = post.marginal_probabilities()
    if policy == 'random':
        return int(rng.choice(eligible))
    if policy == 'static_DRAV':
        return next((int(i) for i in static_rank if post.observed[i] == -1), -1)
    if policy == 'adaptive_DRAV':
        scores, influence = audit_one_step_scores(post,solver,w,cap=evsi_cap)
        return int(sorted(eligible,key=lambda i:(-scores[i],-influence[i],int(i)))[0])
    entropy = -(p*np.log(np.clip(p,1e-12,1)) + (1-p)*np.log(np.clip(1-p,1e-12,1)))
    if policy == 'adaptive_entropy':
        return int(sorted(eligible,key=lambda i:(-entropy[i],int(i)))[0])
    if policy == 'source_disagreement':
        # Unlike former v1.0, this prioritizes source conflict and network
        # footprint, not the same entropy ordering.
        influence = post.A.astype(float) @ (w*post.residual())
        return int(sorted(eligible,key=lambda i:(-source_mismatch[i],-influence[i],int(i)))[0])
    if policy == 'spatial_stratified':
        return int(sorted(eligible,key=lambda i:(int(group_audited_counts[post.group[i]]),-entropy[i],int(i)))[0])
    if policy == 'marginal_coverage':
        influence = (post.A.astype(float) @ (w*post.residual()))*p*(1-p)
        return int(sorted(eligible,key=lambda i:(-influence[i],int(i)))[0])
    raise ValueError(policy)


def setup_problem(city, minutes, profile, instance_seed, max_sites=80, group_m=800):
    src = city['categories']['grocery']
    pois = src['merged']; dist = src['dist']
    if profile == 'observed_inventory':
        take = np.ones(len(pois), bool)
    elif profile == 'service_stress_0.35':
        rng = np.random.default_rng(stable_seed('service_profile',city['city'],instance_seed))
        take = rng.random(len(pois)) < .35
    else:
        raise ValueError(profile)
    p = [x for x,k in zip(pois,take) if k]
    dd = dist[take]
    if len(p) < 4: raise ValueError('Need at least four candidate POIs')
    demand = city['demand']
    pop = demand['pop'].to_numpy()
    xy = np.array([(q['x'],q['y']) for q in p])
    demand_xy = demand[['x','y']].to_numpy()
    groups = grid_groups(xy,group_m)
    pr = np.asarray([.96 if q['osm'] and q['ov'] else (.83 if q['osm'] else .72) for q in p])
    mismatch = np.asarray([int(q['osm'] != q['ov']) for q in p])
    cutoff = minutes*60*1.2
    A = dd <= cutoff
    # Stable quadrant weights are based on observed OSM baseline; not social equity.
    observed_osm = np.asarray([q['osm'] for q in p])
    from wp2a_core import normalized_weights, reach_matrix
    base_cov = A[observed_osm].any(axis=0) if observed_osm.any() else np.zeros(len(demand),bool)
    w, wn, quadrants = normalized_weights(demand,base_cov,lam=.5)
    sites = select_site_nodes(city,max_sites)
    B = reach_matrix(city['graph'], sites, city['demand_nodes'],cutoff_m=cutoff)
    solver = ExactPairSolver(B,max_sites=max_sites)
    return dict(city=city['city'],minutes=minutes,profile=profile,pois=p,n=len(p),A=A,
                dist=dd,poi_xy=xy,demand_xy=demand_xy,groups=groups,pr=pr,mismatch=mismatch,
                w=wn,pop=pop,quadrants=quadrants,sites=sites,B=B,solver=solver)


def frozen_truth_fixture(problem, scenario, seed):
    """Create one truth + geo perturbation per city/profile/scenario/seed.

    Deliberately independent of walk threshold, policy, and budget. Every
    threshold uses identical validity labels and perturbation coordinates.
    """
    identity = (problem['city'], problem['profile'], scenario, int(seed))
    truth_rng = np.random.default_rng(stable_seed('v1.2_truth', *identity))
    truth, failed = conditional_truth(problem['pr'], problem['groups'], scenario, truth_rng)
    if scenario == 'label_geo_stress':
        geo_rng = np.random.default_rng(stable_seed('v1.2_geo', *identity))
        delta = geo_rng.normal(0, 65., size=problem['poi_xy'].shape)
    else:
        delta = np.zeros_like(problem['poi_xy'], dtype=np.float64)
    truth_digest = hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest()
    geo_digest = hashlib.sha256(np.ascontiguousarray(delta).tobytes()).hexdigest()
    return truth, failed, delta, truth_digest, geo_digest


def run_block(problem, scenario, seed, budgets=(0,5,10,20), evsi_cap=12, policies=POLICIES):
    """Paired policies, identical validity/geo truth across all time thresholds."""
    if not budgets or budgets[0] != 0 or sorted(set(budgets)) != list(budgets):
        raise ValueError('budgets must be strictly increasing and include zero')
    maxb = max(budgets)
    if maxb > problem['n']:
        raise ValueError('Budget exceeds eligible POI count')
    truth, failed_groups, geo_delta, validity_sha, geo_sha = frozen_truth_fixture(problem, scenario, seed)
    real_A = scenario_reach(problem['A'],problem['dist'],problem['poi_xy'],
                            problem['demand_xy'],problem['minutes']*72,scenario,delta_xy=geo_delta)
    reach_sha = hashlib.sha256(np.ascontiguousarray(real_A).tobytes()).hexdigest()
    residual_true = (~real_A[truth.astype(bool)].any(axis=0)).astype(float) if truth.any() else np.ones(problem['A'].shape[1])
    solver=problem['solver'];w=problem['w']
    oracle_pair,oracle_loss=solver.solve(w*residual_true)
    rows=[];steps=[]
    for policy in policies:
        post=GroupOutagePosterior(problem['pr'],problem['groups'],problem['A'])
        policy_rng=np.random.default_rng(stable_seed('v1.2_policy',problem['city'],problem['minutes'],problem['profile'],scenario,seed,policy))
        static_scores,static_impact=audit_one_step_scores(post,solver,w,cap=evsi_cap) if policy=='static_DRAV' else (None,None)
        static_rank = (np.array(sorted(range(problem['n']),key=lambda i:(-static_scores[i],-static_impact[i],i)))
                       if policy=='static_DRAV' else np.arange(problem['n']))
        group_counts=np.zeros(int(problem['groups'].max())+1,int)
        selected=[]
        for t in range(maxb+1):
            if t in budgets:
                pair,posterior_loss=solver.solve(w*post.residual())
                uncovered=1.-solver.site_reach(pair).astype(float)
                realized_loss=float(w @ (residual_true*uncovered))
                if realized_loss < oracle_loss-3e-6:
                    raise AssertionError('Oracle undercut: invalid regret calculation')
                regret=max(0.,realized_loss-oracle_loss)
                pop_cov=1.-float(problem['pop'] @ (residual_true*uncovered))/problem['pop'].sum()
                group_cov=[]
                for q in np.unique(problem['quadrants']):
                    mask=problem['quadrants']==q
                    group_cov.append(1.-float(problem['pop'][mask] @ (residual_true[mask]*uncovered[mask]))/problem['pop'][mask].sum())
                rows.append(dict(city=problem['city'],minutes=problem['minutes'],profile=problem['profile'],
                                 scenario=scenario,seed=int(seed),policy=policy,budget=t,regret=regret,
                                 true_loss=realized_loss,oracle_loss=oracle_loss,posterior_loss=posterior_loss,
                                 population_coverage=pop_cov,worst_quadrant_coverage=min(group_cov),
                                 quadrant_gap=max(group_cov)-min(group_cov),selected_site_a=int(problem['sites'][pair[0]]),
                                 selected_site_b=int(problem['sites'][pair[1]]),
                                 inspected_invalid=int(np.sum(truth[np.array(selected,dtype=int)]==0)),
                                 n_poi=problem['n'],candidate_sites=len(problem['sites']),
                                 model_outage_prior=.08,truth_failed_groups=failed_groups,
                                 truth_validity_sha256=validity_sha,geo_shift_sha256=geo_sha,
                                 truth_sha256=validity_sha,reach_sha256=reach_sha))
            if t==maxb:break
            index=choose_policy(policy,post,solver,w,policy_rng,selected,
                                problem['mismatch'],group_counts,static_rank,evsi_cap)
            if index < 0:raise AssertionError('Ran out of possible audits before budget')
            pre_pair,_=solver.solve(w*post.residual())
            outcome=int(truth[index])
            post.record(index,outcome)
            group_counts[post.group[index]]+=1
            selected.append(index)
            aft_pair,_=solver.solve(w*post.residual())
            steps.append(dict(city=problem['city'],minutes=problem['minutes'],profile=problem['profile'],
                              scenario=scenario,seed=int(seed),policy=policy,step=t+1,
                              audited_candidate=index,source_disagreement=int(problem['mismatch'][index]),
                              observed_valid=outcome,group=int(post.group[index]),
                              decision_changed=int(pre_pair!=aft_pair),truth_validity_sha256=validity_sha,
                              geo_shift_sha256=geo_sha,truth_sha256=validity_sha,reach_sha256=reach_sha))
    return pd.DataFrame(rows),pd.DataFrame(steps),dict(oracle_loss=oracle_loss,
              truth_validity_sha256=validity_sha, geo_shift_sha256=geo_sha,
              reach_sha256=reach_sha,zero_baseline=float(oracle_loss)==0.,n_poi=problem['n'],
              truth_failed_groups=failed_groups,scenario=scenario,seed=int(seed))


def _check_zip_names(z):
    needed=['osm_walk.graphml','osm_poi.geojson','overture_poi_reclassified.geojson','ghsl_pop_clip.tif']
    for city in ('Tashkent','Samarkand','Nukus'):
        for filename in needed:
            if f'live2020/{city}/{filename}' not in z.namelist():
                raise FileNotFoundError(f'Missing WP1 field: {city}/{filename}')


def write_zip(results, name=None):
    results=Path(results)
    out=Path(name) if name else results.parent/'DRAV15_WP2_B2_R_EVIDENCE_v1_2.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(results.rglob('*')):
            if file.is_file() and file.suffix not in ('.tmp',) and 'input' not in file.relative_to(results).parts:
                z.write(file,arcname=str(file.relative_to(results)))
    return out


def run_bundle(wp1_path,out_dir,seeds=30,minutes=(5,8,10),budgets=(0,5,10,20),
               profiles=PROFILES,scenarios=SCENARIOS,cities=('Tashkent','Samarkand','Nukus'),
               evsi_cap=12,max_sites=80,policies=POLICIES,seed_start=FULL_SEED_START):
    wp1_path=Path(wp1_path);out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(wp1_path) as z:_check_zip_names(z)
    module_fp=fingerprint(Path(__file__))
    core_fp=fingerprint(Path(__file__).with_name('wp2a_core.py'))
    stats_fp=fingerprint(Path(__file__).with_name('confirmatory_stats.py'))
    proto_fp=fingerprint(Path(__file__).with_name('FROZEN_CONFIRMATORY_PROTOCOL_v1_2.md'))
    if not minutes or len(set(minutes))!=len(minutes) or not set(minutes).issubset({5,8,10}):
        raise ValueError('Supported pre-registered thresholds: 5, 8, 10 minutes')
    if int(seeds)<1 or int(seed_start)<=0:
        raise ValueError('Invalid seed specification')
    if PILOT_SEEDS.intersection(range(int(seed_start),int(seed_start)+int(seeds))):
        raise ValueError('Confirmatory seeds must not overlap exploratory PILOT seeds')
    if 10 not in budgets:
        raise ValueError('Primary confirmatory audit budget 10 is required')
    if not {'adaptive_DRAV','static_DRAV'}.issubset(policies):
        raise ValueError('Pre-registered comparison policies must be included')
    cfg=dict(version=VERSION,wp1_sha256=fingerprint(wp1_path),source_sha256=module_fp,wp2a_sha256=core_fp,
             seeds=int(seeds),seed_start=int(seed_start),seed_end=int(seed_start)+int(seeds)-1,
             analysis_sha256=stats_fp,protocol_sha256=proto_fp,minutes=list(minutes),budgets=list(budgets),profiles=list(profiles),
             scenarios=list(scenarios),cities=list(cities),evsi_cap=int(evsi_cap),max_sites=int(max_sites),
             policies=list(policies),poi_category='grocery',population_proxy='GHSL2020',
             demand_grid_m=400,walk_mps=1.2,geo_aoi_radius_m=2500,equity_proxy='spatial_quadrants',
             ground_truth='synthetic_only',site_status='hypothetical; not checked for legal or physical buildability',
             truth_pairing='validity+geoshift frozen across minute thresholds',
             primary_comparison='static_DRAV minus adaptive_DRAV at budget10, seed-level mean over fixed design',
             inference_unit='30 Monte Carlo seeds, NOT city/scenario records; fixed 3 geographies')
    config_file=out/'run_config.json'
    if config_file.exists():
        if json.loads(config_file.read_text())!=cfg:
            raise ValueError('Checkpoint config/input/source fingerprint differs: choose NEW output directory')
    else:atomic_json(config_file,cfg)
    inputs=extract_inputs(wp1_path,out/'input')
    for city_name in cities:
        print(f'[WP2-B2] Loading real WP1 geodata: {city_name}',flush=True)
        t0=time.monotonic()
        city=audit_poi(inputs/city_name,city_name)
        print(f'[WP2-B2] {city_name} loaded in {time.monotonic()-t0:.1f}s',flush=True)
        for minute,profile in itertools.product(minutes,profiles):
            # profile realization is frozen across all synthetic truth draws to
            # remove accidental policy-specific service availability.
            problem=setup_problem(city,minute,profile,instance_seed=20261001,max_sites=max_sites)
            for scenario in scenarios:
                for seed in range(seed_start,seed_start+seeds):
                    base=f'{city_name}__m{minute}__{profile}__{scenario}__s{seed}'
                    dst=out/'blocks';dst.mkdir(exist_ok=True)
                    data_file=dst/f'{base}.csv';steps_file=dst/f'{base}_steps.csv';meta_file=dst/f'{base}.json'
                    if data_file.exists() and steps_file.exists() and meta_file.exists():
                        meta=json.loads(meta_file.read_text())
                        if meta.get('data_sha256')==fingerprint(data_file) and meta.get('steps_sha256')==fingerprint(steps_file) and meta.get('num_rows')==len(policies)*len(budgets) and meta.get('num_steps')==len(policies)*max(budgets):
                            print(f'[CHECKPOINT] {base}',flush=True);continue
                        raise RuntimeError('Checkpoint corruption/partial mismatch: ' + base + '. Preserve evidence and choose a new output directory.')
                    t=time.monotonic()
                    data,steps,meta=run_block(problem,scenario,seed,budgets,evsi_cap,policies)
                    safe_csv(data_file,data);safe_csv(steps_file,steps)
                    meta.update(dict(data_sha256=fingerprint(data_file),steps_sha256=fingerprint(steps_file),
                                     runtime_seconds=round(time.monotonic()-t,3),num_rows=len(data),num_steps=len(steps)))
                    atomic_json(meta_file,meta)
                    print(f'[COMPLETE] {base} {meta["runtime_seconds"]}s',flush=True)
    files=sorted((out/'blocks').glob('*.csv'))
    dframes=[pd.read_csv(f) for f in files if not f.name.endswith('_steps.csv')]
    sframes=[pd.read_csv(f) for f in files if f.name.endswith('_steps.csv')]
    df=pd.concat(dframes,ignore_index=True);sf=pd.concat(sframes,ignore_index=True)
    expected_blocks=len(cities)*len(minutes)*len(profiles)*len(scenarios)*seeds
    expected_rows=expected_blocks*len(policies)*len(budgets)
    if len(df)!=expected_rows:raise AssertionError(f'Only {len(df)}/{expected_rows} rows')
    if df.duplicated(['city','minutes','profile','scenario','seed','policy','budget']).any():
        raise AssertionError('Duplicate experimental keys')
    if df.groupby(['city','minutes','profile','scenario','seed','budget'])['truth_validity_sha256'].nunique().max()!=1:
        raise AssertionError('Validity truth not paired across policies')
    frozen_keys=['city','profile','scenario','seed']
    for field in ['truth_validity_sha256','geo_shift_sha256']:
        if df.groupby(frozen_keys)[field].nunique().max()!=1:
            raise AssertionError('FAILED cross-threshold paired truth: '+field)
    # Grid structure and within-stratum completeness.
    if df.groupby(['city','minutes','profile','scenario','seed','policy']).budget.nunique().min()!=len(budgets):
        raise AssertionError('Incomplete policies/budgets')
    if len(sf)!=expected_blocks*len(policies)*max(budgets):
        raise AssertionError('Incomplete action log')
    if sf.duplicated(['city','minutes','profile','scenario','seed','policy','step']).any():
        raise AssertionError('Repeated audit steps')
    if (df.regret < -1e-10).any() or not np.isfinite(df.regret.to_numpy()).all():
        raise AssertionError('Invalid regrets')
    if not np.allclose(df.true_loss-df.oracle_loss,df.regret,atol=1e-8):
        raise AssertionError('Regret identity fails')
    # No repeated inspections of same POI for a policy in one block.
    if sf.duplicated(['city','minutes','profile','scenario','seed','policy','audited_candidate']).any():
        raise AssertionError('Duplicate verification of POI')
    safe_csv(out/'WP2B2_all_runs.csv',df)
    safe_csv(out/'WP2B2_audit_actions.csv',sf)
    summary=df.groupby(['city','minutes','profile','scenario','policy','budget'],as_index=False).agg(
        mean_regret=('regret','mean'),median_regret=('regret','median'),sd_regret=('regret','std'),
        mean_population_coverage=('population_coverage','mean'),mean_quadrant_gap=('quadrant_gap','mean'),
        zero_regret_share=('regret',lambda a:float(np.mean(np.asarray(a)<=1e-10))))
    safe_csv(out/'WP2B2_group_summary.csv',summary)
    ref=df[df.policy=='adaptive_DRAV'][['city','minutes','profile','scenario','seed','budget','regret']].rename(columns={'regret':'drav_regret'})
    paired=df.merge(ref,on=['city','minutes','profile','scenario','seed','budget'],validate='many_to_one')
    paired['drav_improvement']=paired['regret']-paired['drav_regret']
    safe_csv(out/'WP2B2_paired_differences.csv',paired)
    # Confirmatory inference only uses fresh seed-level paired differences.
    # Fixed city/profile/scenario/minute factorial combinations are NOT independent cities.
    from confirmatory_stats import produce_confirmatory_tables
    confirmatory=produce_confirmatory_tables(df,sf,out,primary_budget=10,
        expected_seeds=list(range(seed_start,seed_start+seeds)))
    # Equal weight per independent scenario/seed/city/profile/minute; bootstrap
    # paired at city x profile x scenario x seed cluster, not individual runs.
    risk={}
    for key,grp in df[df.budget==max(budgets)].groupby('policy'):
        risk[key]={'mean_regret':float(grp.regret.mean()),'zero_regret_fraction':float((grp.regret<=1e-10).mean()),
                   'n_cases':int(len(grp))}
    result=dict(config=cfg,blocks_expected=expected_blocks,rows_expected=expected_rows,
                blocks_completed=len(list((out/'blocks').glob('*.json'))),rows_actual=len(df),
                action_rows=len(sf),max_budget_risk=risk,confirmatory=confirmatory,
                warning='ALL POI truth is synthetic, real ground-truth validation is pending. Group model is assumed, not calibrated. Service-stress and candidate sites are counterfactual.')
    atomic_json(out/'run_summary.json',result)
    # Exact file hashes for all final outputs; excludes caches and large extracted inputs.
    final_outputs=sorted(x for x in out.iterdir() if x.is_file() and x.name!='checksum_manifest.json')
    atomic_json(out/'checksum_manifest.json',{f.name:fingerprint(f) for f in final_outputs})
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--wp1',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seeds',type=int,default=30);p.add_argument('--seed-start',type=int,default=FULL_SEED_START);p.add_argument('--minutes',type=int,nargs='+',default=[5,8,10])
    p.add_argument('--budgets',type=int,nargs='+',default=[0,5,10,20])
    p.add_argument('--cities',nargs='+',default=['Tashkent','Samarkand','Nukus'])
    p.add_argument('--profiles',nargs='+',default=list(PROFILES))
    p.add_argument('--scenarios',nargs='+',default=list(SCENARIOS))
    p.add_argument('--evsi-cap',type=int,default=12)
    args=p.parse_args()
    run_bundle(args.wp1,args.out,args.seeds,tuple(args.minutes),tuple(args.budgets),
               tuple(args.profiles),tuple(args.scenarios),tuple(args.cities),args.evsi_cap,seed_start=args.seed_start)
