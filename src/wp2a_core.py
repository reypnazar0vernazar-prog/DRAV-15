"""DRAV15 WP2-A/B pilot: deterministic, rerunnable, *synthetic-oracle* audit.
No measured POI validity is inferred from source disagreement. No AI model is trained.
"""
from __future__ import annotations
import hashlib, json, math, os, zipfile, time, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import networkx as nx
import rasterio
from rasterio.transform import xy as raster_xy
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

CITIES = {'Tashkent': (41.3111,69.2797), 'Samarkand': (39.6542,66.9597), 'Nukus': (42.4600,59.6166)}
CATEGORIES = ('healthcare','education','grocery')
VERSION = 'WP2_AB_v1.0_2026-11-10'

def fingerprint(f):
 h=hashlib.sha256()
 with open(f,'rb') as inp:
  for chunk in iter(lambda:inp.read(1024*1024),''):
   if not chunk:break
   h.update(chunk)
 return h.hexdigest()

def atomic_json(path, data):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.tmp')
 with open(tmp,'w') as f:json.dump(data,f,indent=2,default=str)
 os.replace(tmp,p)

def extract_inputs(zip_path, target):
 """Selectively extract only needed evidence (never unzip untrusted paths blindly)."""
 needed=['osm_walk.graphml','osm_poi.geojson','overture_poi_reclassified.geojson','ghsl_pop_clip.tif']
 target=Path(target);target.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(zip_path) as z:
  for city in CITIES:
   for fname in needed:
    name=f'live2020/{city}/{fname}'
    if name not in z.namelist():raise FileNotFoundError(name)
    dest=target/city/fname;dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists() or dest.stat().st_size!=z.getinfo(name).file_size:
     with z.open(name) as src,open(dest,'wb') as dst:
      import shutil;shutil.copyfileobj(src,dst)
 return target

def local_proj(lat,lon):
 zone=int((lon+180)//6)+1
 epsg=32600+zone if lat>=0 else 32700+zone
 return Transformer.from_crs('EPSG:4326', f'EPSG:{epsg}',always_xy=True),epsg

def load_graph(fname, transformer):
 graph=nx.read_graphml(fname)
 nodes=list(graph.nodes)
 index={n:i for i,n in enumerate(nodes)}
 lon=np.array([float(graph.nodes[n]['x']) for n in nodes]);lat=np.array([float(graph.nodes[n]['y']) for n in nodes]); x,y=transformer.transform(lon,lat)
 # Undirected pedestrian approximation; preserve minimum length of parallel edges.
 # Skips malformed lengths; do not treat geometry straight lines as route weights.
 edges={}
 for u,v,d in graph.edges(data=True):
  try:l=float(d['length'])
  except (ValueError,KeyError,TypeError):continue
  if not np.isfinite(l) or l<=0:continue
  i,j=index[u],index[v]
  if i==j:continue
  a,b=(i,j) if i<j else (j,i)
  if (a,b) not in edges or l<edges[(a,b)]:edges[(a,b)]=l
 ii=[];jj=[];vv=[]
 for (i,j),val in edges.items(): ii.extend((i,j)); jj.extend((j,i));vv.extend((val,val))
 sp=coo_matrix((np.array(vv,dtype=np.float32),(ii,jj)),shape=(len(nodes),len(nodes))).tocsr()
 return sp, cKDTree(np.c_[x,y]),np.array(x),np.array(y),len(nodes),len(edges)

def read_geojson(path,transformer,center_xy,radius_m=4100):
 with open(path) as f:obj=json.load(f)
 raw=[]
 for ft in obj['features']:
  cat=ft['properties'].get('category')
  geom=ft.get('geometry') or {}
  if cat not in CATEGORIES or geom.get('type')!='Point':continue
  lon,lat=geom['coordinates'][:2]
  if not (-180<float(lon)<180 and -90<float(lat)<90):continue
  x,y=transformer.transform(float(lon),float(lat))
  if math.hypot(x-center_xy[0],y-center_xy[1])>radius_m+100:continue
  pr=ft['properties'];raw.append({'category':cat,'x':x,'y':y,'source_id':str(pr.get('source_id','')),'name':str(pr.get('name') or '').strip()})
 return raw

def get_demands(raster_path,trans,center_xy,radius_m=2500,grid_m=400):
 with rasterio.open(raster_path) as ds:
  if str(ds.crs)!='EPSG:4326': raise AssertionError('Only EPSG:4326 raster supported; avoid hidden reprojection')
  arr=ds.read(1).astype(float)
  good=np.isfinite(arr)&(arr>=0)
  if ds.nodata is not None: good &= arr!=ds.nodata
  yy,xx=np.where(good & (arr>0))
  lon,lat=raster_xy(ds.transform,yy,xx,offset='center')
  x,y=trans.transform(np.asarray(lon),np.asarray(lat))
  pop=arr[yy,xx]
 sel=(x-center_xy[0])**2+(y-center_xy[1])**2<=radius_m**2
 x,y,pop=x[sel],y[sel],pop[sel]
 # 400-m population-weighted spatial bins; no claim these are actual neighborhoods.
 ix=np.floor((x-center_xy[0]+radius_m)/grid_m).astype(int)
 iy=np.floor((y-center_xy[1]+radius_m)/grid_m).astype(int)
 df=pd.DataFrame({'ix':ix,'iy':iy,'px':x*pop,'py':y*pop,'pop':pop})
 agg=df.groupby(['ix','iy'],as_index=False).sum(numeric_only=True)
 agg['x']=agg['px']/agg['pop'];agg['y']=agg['py']/agg['pop']
 return agg[['x','y','pop']].reset_index(drop=True),{'cells_in_radius':int(sel.sum()),'sum_in_radius':float(pop.sum()),'bin_count':int(len(agg))}

def cluster_cross_source(osm,ov,cat,matching_dist_m=15):
 """Conservative location-only POI candidate matching, NOT identity validation."""
 a=[p for p in osm if p['category']==cat];b=[p for p in ov if p['category']==cat]
 available=set(range(len(b)))
 bt=cKDTree(np.array([(p['x'],p['y']) for p in b])) if b else None
 out=[]
 for p in a:
  j=None
  if bt is not None:
   ds,idx=bt.query([p['x'],p['y']],k=min(5,len(b)),distance_upper_bound=matching_dist_m)
   for d,ix in zip(np.atleast_1d(ds),np.atleast_1d(idx)):
    if np.isfinite(d) and int(ix) in available: j=int(ix);break
  if j is not None:
   available.remove(j)
   out.append({'x':p['x'],'y':p['y'],'osm':True,'ov':True,'id':'both:'+p['source_id']})
  else:out.append({'x':p['x'],'y':p['y'],'osm':True,'ov':False,'id':'osm:'+p['source_id']})
 for j in sorted(available):p=b[j];out.append({'x':p['x'],'y':p['y'],'osm':False,'ov':True,'id':'ov:'+p['source_id']})
 return out

def snap(points,tree,max_snap_m=250):
 if not points:return np.zeros(0,dtype=int),np.zeros(0,dtype=bool),np.zeros(0)
 ds,idx=tree.query(np.array([(p['x'],p['y']) for p in points]))
 return np.array(idx,dtype=int),np.asarray(ds<=max_snap_m,dtype=bool),np.asarray(ds)

def reach_matrix(sp,from_nodes,to_nodes,cutoff_m=1440,chunk=40):
 """Boolean shortest-path reachability in batches; uses graph length, not Euclidean access."""
 from_nodes=np.asarray(from_nodes,dtype=int)
 to_nodes=np.asarray(to_nodes,dtype=int)
 out=np.zeros((len(from_nodes),len(to_nodes)),dtype=bool)
 for start in range(0,len(from_nodes),chunk):
  ids=from_nodes[start:start+chunk]
  dist=dijkstra(sp,directed=False,indices=ids,limit=cutoff_m)
  out[start:start+len(ids),:]=(np.atleast_2d(dist)[:,to_nodes]<=cutoff_m+1e-7)
 return out

def audit_poi(city_dir, city, score_radius_m=2500, speed_mps=1.2,minutes=(5,10,15,20),grid_m=400):
 lat,lon=CITIES[city];trans,epsg=local_proj(lat,lon);cx,cy=trans.transform(lon,lat)
 sp,tree,nx_,ny_,nn,ne=load_graph(Path(city_dir)/'osm_walk.graphml',trans)
 d,dmeta=get_demands(Path(city_dir)/'ghsl_pop_clip.tif',trans,(cx,cy),score_radius_m,grid_m)
 dnodes,valid_d,dd=snap([{'x':r.x,'y':r.y} for r in d.itertuples()],tree,max_snap_m=300)
 if not valid_d.all():
  d=d.loc[valid_d].reset_index(drop=True);dnodes=dnodes[valid_d]
 osm=read_geojson(Path(city_dir)/'osm_poi.geojson',trans,(cx,cy))
 ov=read_geojson(Path(city_dir)/'overture_poi_reclassified.geojson',trans,(cx,cy))
 maxcut=max(minutes)*60*speed_mps
 overview=[]; categories={}
 for cat in CATEGORIES:
  merged=cluster_cross_source(osm,ov,cat)
  pn,pok,ds=snap(merged,tree,max_snap_m=250)
  merged=[p for p,ok in zip(merged,pok) if ok]
  pn=pn[pok]; all_length=reach_matrix(sp,pn,dnodes,cutoff_m=maxcut)
  # Need multiple radii: recompute with shortest distances (reach_matrix gives booleans only).
  # Bounded source-by-demand distance matrix, with limited batches to keep RAM bounded.
  distances=np.full((len(pn),len(dnodes)),np.inf,dtype=np.float32)
  for st in range(0,len(pn),40):
   v=dijkstra(sp,directed=False,indices=pn[st:st+40],limit=maxcut)
   distances[st:st+40]=np.atleast_2d(v)[:,dnodes]
  for source in ('osm','ov','union'):
   mask=np.array([p.get(source,True) for p in merged]) if source!='union' else np.ones(len(merged),dtype=bool)
   for mins in minutes:
    reach=(distances[mask]<=mins*60*speed_mps).any(axis=0) if mask.any() else np.zeros(len(d),dtype=bool)
    weighted=float(np.sum(d['pop'].to_numpy()*reach)/d['pop'].sum()) if d['pop'].sum()>0 else float('nan')
    overview.append(dict(city=city,category=cat,source=source,minutes=mins,coverage=weighted,service_count=int(mask.sum()),demand_bins=len(d),pop_sum=float(d['pop'].sum())))
  categories[cat]={'merged':merged,'nodes':pn,'dist':distances,'cover_10':distances <= (10*60*speed_mps), 'cover_15':distances <= (15*60*speed_mps)}
 return {'city':city,'graph':sp,'tree':tree,'demand':d,'demand_nodes':dnodes,'graph_info':{'graph_nodes':nn,'unique_undirected_edges':ne,'epsg':epsg}, 'demand_meta':dmeta,'overview':overview,'categories':categories}

def normalized_weights(demand,osm_coverage,lam=.5):
 """Spatial quadrant equity *proxy*, not social/demographic equity."""
 d=demand.copy();x=d.x.to_numpy();y=d.y.to_numpy();p=d['pop'].to_numpy()
 groups=(x>=np.median(x)).astype(int)+2*(y>=np.median(y)).astype(int)
 low=np.zeros_like(p)
 for grp in np.unique(groups):
  mask=groups==grp
  q=np.sum(p[mask]*osm_coverage[mask])/max(1e-9,p[mask].sum())
  low[mask]=1-q
 w=p*(1+lam*low)
 return w,w/max(w.sum(),1e-12),groups

def opt_pair(uncovered_weight,site_coverage):
 """EXACT k=2 maximum coverage on supplied discretized candidate site set."""
 B=np.asarray(site_coverage,dtype=np.float64)
 w=np.asarray(uncovered_weight,dtype=np.float64)
 n=B.shape[0]
 if n<2:raise ValueError('Need >=2 possible sites')
 single=B@w
 overlap=(B*w)@B.T
 gain=single[:,None]+single[None,:]-overlap
 np.fill_diagonal(gain,-np.inf)
 k=int(np.argmax(gain));i,j=np.unravel_index(k,gain.shape)
 m=np.maximum(B[i],B[j])
 loss=float(np.sum(w*(1-m)))
 return (int(i),int(j)),loss

def residual_prob(A,prob):
 """Independent synthetic Bernoulli existence model; no real calibration claim."""
 # at probabilities 1, log = -inf and arrays with 0 coverage should not cause 0 * inf.
 if np.any(prob>=1):
  live=(prob>=1)
  r=np.exp((np.log1p(-np.clip(prob[~live],0,.999999)) @ A[~live].astype(float)))
  r[A[live].any(axis=0)]=0.
  return r
 return np.exp(np.log1p(-np.clip(prob,0,.999999)) @ A.astype(float))

def one_step_dravi(p,A,w,B,candidate_cap=35):
 """Compute exact one-step expected value of verification for preselected high-pivotal POIs.
 POI screening is only a compute-saving approximation; value calculation itself is exact
 for k=2 candidate-site optimization and the independent posterior model.
 """
 r=residual_prob(A,p)
 _,L=opt_pair(w*r,B)
 pivotal=(A*(w*r)[None,:]).sum(axis=1)*p/(1-p) # neglect constants for shortlist
 n=len(p)
 order=np.argsort(-pivotal,kind='stable')[:min(candidate_cap,n)]
 scores=np.zeros(n,dtype=float)
 for i in order:
  ri=r.copy();mask=A[i]
  r0=ri.copy();r0[mask]=r[mask]/max(1e-12,1-p[i]);r1=ri.copy();r1[mask]=0.
  _,L0=opt_pair(w*r0,B);_,L1=opt_pair(w*r1,B)
  scores[i]=max(0.,L-((1-p[i])*L0+p[i]*L1))
 # stable tie-breaking with pivotal, score dominates on >0, fallback to influence.
 ranking=sorted(range(n),key=lambda i:(-scores[i],-pivotal[i],i))
 return np.asarray(ranking,dtype=int), scores,pivotal

def run_city_b(city_result, minutes=10,site_k=2,seed_count=10,budgets=(0,5,10,20),candidate_cap=35,lam=.5,truth_shifts=(-.10,0.,.10)):
 if site_k!=2:raise ValueError('This version validates EXACT k=2 only')
 cat='grocery';d=city_result['demand'];info=city_result['categories'][cat]
 pois=info['merged'];n=len(pois)
 if n<5:raise ValueError('insufficient POI')
 A=info['dist']<=minutes*60*1.2
 # Location candidates: 400-m demand-bin representative graph nodes; exclude duplicate graph nodes.
 nodes=city_result['demand_nodes'];site_nodes=np.unique(nodes)
 B=reach_matrix(city_result['graph'],site_nodes,nodes,cutoff_m=minutes*60*1.2)
 if B.shape[0]<2:raise ValueError('Too few prospective sites')
 osm_mask=np.array([p['osm'] for p in pois],dtype=bool)
 osm_cov=A[osm_mask].any(axis=0) if osm_mask.any() else np.zeros(len(d),dtype=bool)
 w,wn,groups=normalized_weights(d,osm_cov,lam=lam)
 # These are user-configurable scenario assumptions, NOT empirically estimated POI validity.
 prior=np.array([.96 if x['osm'] and x['ov'] else (.83 if x['osm'] else .72) for x in pois])
 entropy= -prior*np.log(prior)-(1-prior)*np.log1p(-prior)
 disagreement=np.array([int(x['osm']!=x['ov']) for x in pois])
 drav_order,drav_scores,pivot=one_step_dravi(prior,A,wn,B,candidate_cap)
 ent_order=np.argsort(-entropy,kind='stable')
 dis_order=np.lexsort((-entropy,-disagreement))
 out=[]
 # CRN: identical truth for all strategies and budgets within each seed.
 for shift in truth_shifts:
  for seed in range(202601,202601+seed_count):
   rng=np.random.default_rng(seed)
   truth_prob=np.clip(prior+shift,.02,.98)
   truth=(rng.random(n)<truth_prob).astype(float)
   truth_residual=residual_prob(A,truth)
   oracle_pair,oracle_loss=opt_pair(wn*truth_residual,B)
   random_order=rng.permutation(n)
   orders={'random':random_order,'entropy':ent_order,'source_disagreement':dis_order,'DRAV_one_step':drav_order}
   for policy,ranking in orders.items():
    for budget in budgets:
     idx=ranking[:min(budget,n)]
     posterior=prior.copy();posterior[idx]=truth[idx]
     site_pair,_=opt_pair(wn*residual_prob(A,posterior),B)
     covered_sites=B[site_pair[0]]|B[site_pair[1]]
     true_missing=truth_residual*(1-covered_sites)
     true_loss=float(np.sum(wn*true_missing))
     pop=d['pop'].to_numpy()
     population_coverage=float(1-np.dot(pop,true_missing)/pop.sum())
     group_cover=[]
     for g in np.unique(groups):
      m=groups==g
      group_cover.append(1-np.dot(pop[m],true_missing[m])/pop[m].sum())
     regret=float(true_loss-oracle_loss)
     if regret<-1e-9:raise AssertionError('negative oracle regret; invalid solver')
     out.append({'city':city_result['city'],'scenario':f'synthetic_truth_shift_{shift:+.2f}','truth_shift':shift,'category':cat,'minutes':minutes,'sites_k':2,'seed':seed,'policy':policy,'budget':budget,'loss':true_loss,'oracle_loss':oracle_loss,'regret':max(0.,regret),'population_coverage':population_coverage,'worst_quadrant_coverage':min(group_cover),'quadrant_gap':max(group_cover)-min(group_cover),'audited_n':len(idx),'site_node_i':int(site_nodes[site_pair[0]]),'site_node_j':int(site_nodes[site_pair[1]])})
 diag={'city':city_result['city'],'category':cat,'minutes':minutes,'uncertain_poi_count':n,'candidate_site_count':int(len(site_nodes)),'coverage_poisson_independence_assumption':True,'oracle_type':'synthetic_full_POI_truth_conditional_exact_k2','expected_relevance_scores_positive':int(np.sum(drav_scores>1e-12)),'max_one_step_value':float(drav_scores.max()),'pop_total_grid':float(d['pop'].sum()),'equity_proxy':'4 spatial quadrants based on median coordinates'}
 return pd.DataFrame(out),diag

def run_bundle(zip_path,out_dir,seed_count=10,minutes_for_b=(5,10,15),budgets=(0,5,10,20),max_cities=None):
 p=Path(out_dir);p.mkdir(parents=True,exist_ok=True)
 inp_hash=fingerprint(zip_path)
 cfg={'wp1_sha256':inp_hash,'version':VERSION,'cities':list(CITIES)[:max_cities] if max_cities else list(CITIES),'seed_count':seed_count,'minutes_for_b':list(minutes_for_b),'budgets':list(budgets),'radius_m':2500,'grid_m':400,'walking_mps':1.2,'site_k':2,'category_for_b':'grocery','candidate_cap':35,'equity_lambda':.5}
 conf_file=p/'run_config.json'
 if conf_file.exists():
  old=json.loads(conf_file.read_text())
  if old!=cfg:raise ValueError('Existing output has different run configuration or input checksum. Choose new output directory for this run.')
 else:atomic_json(conf_file,cfg)
 inp=extract_inputs(zip_path,p/'input')
 summary=[];bs=[];manifest={}
 for city in cfg['cities']:
  dest=p/f'{city}_metrics.json'
  bcsv=p/f'{city}_WP2B_runs.csv'
  acsv=p/f'{city}_WP2A_accessibility.csv'
  if all(f.exists() for f in [dest,bcsv,acsv]):
   print(f'{city}: CHECKPOINT reuse')
   summary.append(json.loads(dest.read_text()));bs.append(pd.read_csv(bcsv));continue
  print(f'{city}: computing network accessibility from actual WP1 layers... ',flush=True)
  t=time.monotonic()
  result=audit_poi(inp/city,city)
  pd.DataFrame(result['overview']).to_csv(acsv,index=False)
  print(f'{city}: active verification synthetic-oracle experiment... ',flush=True)
  bs_for_city=[];diags=[]
  for mins in minutes_for_b:
   print(f'{city}: verification at {mins}-minute threshold...',flush=True)
   b1,diag=run_city_b(result,seed_count=seed_count,minutes=mins,budgets=budgets)
   bs_for_city.append(b1);diags.append(diag)
  b=pd.concat(bs_for_city,ignore_index=True)
  b.to_csv(bcsv,index=False)
  met={'city':city,'graph':result['graph_info'],'demand':result['demand_meta'],'B_diagnostics':diags,'elapsed_seconds':round(time.monotonic()-t,2)}
  atomic_json(dest,met)
  summary.append(met);bs.append(b)
  print(f'{city}: finished in {met["elapsed_seconds"]}s',flush=True)
 all_a=pd.concat([pd.read_csv(p/f'{city}_WP2A_accessibility.csv') for city in cfg['cities']],ignore_index=True)
 all_b=pd.concat(bs,ignore_index=True)
 all_a.to_csv(p/'WP2A_all_cities.csv',index=False);all_b.to_csv(p/'WP2B_all_runs.csv',index=False)
 all_b.groupby(['city','minutes','scenario','policy','budget'],as_index=False).agg(mean_regret=('regret','mean'),sd_regret=('regret','std'),median_regret=('regret','median')).to_csv(p/'WP2B_regret_summary.csv',index=False)
 atomic_json(p/'summary.json',{'version':VERSION,'config':cfg,'cities':summary,'disclaimer':'All WP2B oracle labels are SYNTHETIC; actual POI correctness unknown. No empirical accuracy or superiority claim. Census/social equity and real buildable locations not validated.'})
 outfiles=sorted(f for f in p.glob('*') if f.is_file() and f.name!='checksum_manifest.json')
 atomic_json(p/'checksum_manifest.json', {f.name:fingerprint(f) for f in outfiles})
 return p

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser()
 ap.add_argument('--wp1',required=True);ap.add_argument('--out',required=True);ap.add_argument('--seeds',type=int,default=10);ap.add_argument('--cities',type=int,default=3);ap.add_argument('--budget',type=int,nargs='+',default=[0,5,10,20]);ap.add_argument('--minutes',type=int,nargs='+',default=[5,10,15])
 a=ap.parse_args()
 run_bundle(a.wp1,a.out,a.seeds,minutes_for_b=tuple(a.minutes),budgets=tuple(a.budget),max_cities=a.cities)
