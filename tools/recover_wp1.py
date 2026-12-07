"""DRAV-15 WP1-R: selective OSM recovery and taxonomy/QA re-audit.
Inputs: actual WP1 LIVE evidence ZIP; does not fabricate missing geographic data.
This is DATA READINESS QA, not an implemented DRAV-15 method.
"""
from __future__ import annotations
import argparse, collections, csv, datetime, hashlib, json, math, os, shutil, time, zipfile
from pathlib import Path
from typing import Any

CITIES={
    'Tashkent': (41.3111,69.2797),
    'Samarkand': (39.6542,66.9597),
    'Nukus': (42.4619,59.6166),
}
OSM_TAGS={
    'amenity':['hospital','clinic','doctors','pharmacy','school','kindergarten'],
    'healthcare':['hospital','clinic','doctor','pharmacy'],
    'shop':['supermarket','convenience','grocery'],
}
# Strict service archetypes. Broad/ambiguous categories are excluded and audited separately.
OVERTURE_STRICT={
    'healthcare':{'hospital','general_hospital','clinic','medical_clinic','doctor','doctors_office','physician',
                  'medical_center','pharmacy','primary_care_or_general_clinic'},
    'education':{'school','private_school','public_school','primary_school','secondary_school','elementary_school',
                 'middle_school','high_school','kindergarten','preschool','nursery_school'},
    'grocery':{'supermarket','grocery_store','convenience_store','food_market','farmers_market','produce_store'},
}
AMBIGUOUS={'health_care','education','food_and_beverage_store','shopping','place_of_learning',
           'health_food_store','farmers_market'}
OVERPASS_BASES=['https://overpass.private.coffee/api','https://overpass-api.de/api']


def utc_now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def verify_and_extract(zip_path,root):
    """Prevent ZIP path traversal, verify original manifest, copy into distinct recovery workspace."""
    zip_path=Path(zip_path);root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        names=set(z.namelist())
        if 'live2020/manifest.json' not in names:raise ValueError('Expected live2020/manifest.json missing')
        manifest=json.loads(z.read('live2020/manifest.json'))
        for obj in manifest['files']:
            n='live2020/'+obj['file']
            if n not in names:raise ValueError('Manifest file missing: '+n)
            b=z.read(n)
            if hashlib.sha256(b).hexdigest()!=obj['sha256'] or len(b)!=obj['bytes']:
                raise ValueError('SHA256 or size mismatch '+n)
        for info in z.infolist():
            path=Path(info.filename)
            if info.is_dir():continue
            if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0]!='live2020':
                raise ValueError('Unsafe archive path: '+info.filename)
            if 'ghsl_download' in path.parts:continue # large source-raster cache not needed for selective recovery
            # no symlink extraction
            dst=root.joinpath(*path.parts)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src,open(dst,'wb') as dest:shutil.copyfileobj(src,dest)
    return root/'live2020'


def circle(lat,lon,radius_m,n=72):
    from pyproj import Geod
    from shapely.geometry import Polygon
    g=Geod(ellps='WGS84')
    return Polygon([g.fwd(lon,lat,i*360/n,radius_m)[:2] for i in range(n)])


def namesafe(value):
    import pandas as pd
    if value is None or value is pd.NA:return ''
    try:
        if pd.isna(value):return ''
    except (ValueError,TypeError):pass
    s=str(value).strip()
    return '' if s.lower() in {'nan','none','null','<na>'} else s


def osm_category(p):
    amenity=str(p.get('amenity','')).lower();health=str(p.get('healthcare','')).lower();shop=str(p.get('shop','')).lower()
    if amenity in {'hospital','clinic','doctors','pharmacy'} or health in {'hospital','clinic','doctor','pharmacy'}:return 'healthcare'
    if amenity in {'school','kindergarten'}:return 'education'
    if shop in {'supermarket','convenience','grocery'}:return 'grocery'
    return None


def osm_features_from_overpass(city,out,radius_m=2500):
    import osmnx as ox
    import geopandas as gpd
    lat,lon=CITIES[city];halo=radius_m+1600;out=Path(out)
    p_graph=out/'osm_walk.graphml';p_poi=out/'osm_poi.geojson'
    ox.settings.use_cache=True
    ox.settings.cache_folder=str(out.parent.parent/'osm_cache')
    ox.settings.requests_timeout=180
    ox.settings.log_console=False
    results={}
    jobs=[]
    if not p_graph.is_file():jobs.append('graph')
    if not p_poi.is_file():jobs.append('poi')
    if not jobs:return {'action':'using_existing_files','errors':{}}
    errors={}
    for job in jobs:
        done=False
        for base in OVERPASS_BASES:
            ox.settings.overpass_url=base
            ox.settings.overpass_rate_limit=True
            for attempt in range(2):
                try:
                    print(f'  {city}: {job} via {base}, attempt {attempt+1}',flush=True)
                    if job=='graph':
                        G=ox.graph_from_point((lat,lon),dist=halo,network_type='walk',simplify=True,retain_all=True)
                        if G.number_of_nodes()<1:raise ValueError('empty graph')
                        ox.save_graphml(G,filepath=p_graph)
                        results['graph_nodes']=G.number_of_nodes()
                    else:
                        geoms=ox.features_from_polygon(circle(lat,lon,halo),tags=OSM_TAGS)
                        if geoms.crs is None:raise ValueError('Missing CRS in OSM response')
                        geoms=geoms.to_crs('EPSG:4326')
                        rows=[]
                        for idx,r in geoms.iterrows():
                            cat=osm_category(r)
                            if not cat or r.geometry is None or r.geometry.is_empty:continue
                            pt=r.geometry if r.geometry.geom_type=='Point' else r.geometry.representative_point()
                            if not circle(lat,lon,halo).covers(pt):continue
                            rows.append({'source':'OSM','source_id':str(idx),'name':namesafe(r.get('name')),
                                         'category':cat,'geometry':pt})
                        normal=gpd.GeoDataFrame(rows,columns=['source','source_id','name','category','geometry'],geometry='geometry',crs='EPSG:4326')
                        save_gdf(normal,p_poi)
                        results['poi_features']=len(normal)
                    done=True;break
                except Exception as ex:
                    errors[f'{job}@{base}#{attempt+1}']=str(ex)[:600]
                    print('   FAILED:',str(ex)[:180],flush=True)
                    if attempt==0:time.sleep(6)
            if done:break
        if not done:print(f'  {city}: WARNING could not retrieve {job}',flush=True)
    results['errors']=errors
    return results


def save_gdf(gdf,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if len(gdf):gdf.to_file(path,driver='GeoJSON')
    else:path.write_text('{"type":"FeatureCollection","features":[]}',encoding='utf-8')


def clean_existing_osm(path):
    import geopandas as gpd
    if not Path(path).exists():return None
    gdf=gpd.read_file(path)
    if 'name' in gdf.columns:
        gdf['name']=[namesafe(v) for v in gdf['name']]
    save_gdf(gdf,path)
    return gdf


def classify_overture(props):
    tx=props.get('taxonomy') or {}
    hierarchy=tx.get('hierarchy',[]) if isinstance(tx,dict) else []
    terms=[]
    if isinstance(tx,dict):terms.extend([tx.get('primary'),*hierarchy])
    terms.append(props.get('basic_category'))
    terms={str(w or '').lower().replace(' ','_').replace('-','_') for w in terms}
    matches=[k for k,v in OVERTURE_STRICT.items() if terms.intersection(v)]
    if len(matches)==1:return matches[0],'strict'
    if len(matches)>1:return None,'multi_category_review'
    if terms.intersection(AMBIGUOUS):return None,'ambiguous_or_broad'
    if not tx and not props.get('basic_category'):return None,'no_taxonomy'
    return None,'out_of_scope'


def reclassify_overture(raw_path,out_path,lat,lon,radius_m=2500):
    import geopandas as gpd
    from shapely.geometry import shape
    raw=json.loads(Path(raw_path).read_text(encoding='utf-8'))
    rows=[];stats=collections.Counter();poly=circle(lat,lon,radius_m+1600)
    for feat in raw.get('features',[]):
        p=feat.get('properties') or {}
        cat,reason=classify_overture(p)
        stats[reason]+=1
        if not cat:continue
        try:
            geom=shape(feat['geometry'])
            pt=geom if geom.geom_type=='Point' else geom.representative_point()
            if not poly.covers(pt):stats['outside_aoi']+=1;continue
        except Exception:
            stats['invalid_geometry']+=1;continue
        names=p.get('names') or {};name=names.get('primary','') if isinstance(names,dict) else ''
        rows.append({'source':'Overture','source_id':str(feat.get('id') or ''),
                     'name':namesafe(name),'category':cat,'geometry':pt})
    gdf=gpd.GeoDataFrame(rows,columns=['source','source_id','name','category','geometry'],geometry='geometry',crs='EPSG:4326')
    save_gdf(gdf,out_path)
    return gdf,dict(stats),len(raw.get('features',[]))


def candidate_match(osm,ov,radius_m=80):
    """CONSERVATIVE identity candidates, not truth or positional accuracy estimates."""
    from scipy.spatial import cKDTree
    from rapidfuzz.fuzz import token_set_ratio
    from unidecode import unidecode
    import numpy as np
    if not len(osm) or not len(ov):return {'pairs':0,'distance_m':[],'matched_osm_fraction':None,'matched_overture_fraction':None}
    crs=osm.estimate_utm_crs() or 'EPSG:3857'
    a=osm.to_crs(crs).reset_index(drop=True);b=ov.to_crs(crs).reset_index(drop=True)
    candidates=[]
    for cat in ('healthcare','education','grocery'):
        A=a[a.category==cat];B=b[b.category==cat]
        if A.empty or B.empty:continue
        tree=cKDTree(np.array([(p.x,p.y) for p in B.geometry]))
        for ai,row in A.iterrows():
            na=unidecode(namesafe(row.get('name'))).lower().strip()
            for j in tree.query_ball_point([row.geometry.x,row.geometry.y],r=radius_m):
                bi=B.index[j]; other=b.loc[bi];nb=unidecode(namesafe(other.get('name'))).lower().strip()
                d=float(row.geometry.distance(other.geometry))
                # If both named but disagree, only extremely close points are proposed.
                if na and nb and token_set_ratio(na,nb)<65 and d>15:continue
                if (not na or not nb) and d>20:continue
                candidates.append((d,ai,bi))
    used_a=set();used_b=set();matched=[]
    for d,ai,bi in sorted(candidates):
        if ai in used_a or bi in used_b:continue
        used_a.add(ai);used_b.add(bi);matched.append((d,ai,bi))
    return {'pairs':len(matched),'distance_m':[round(d,1) for d,_,_ in matched],
            'matched_osm_fraction':round(len(matched)/len(osm),4),
            'matched_overture_fraction':round(len(matched)/len(ov),4),
            'sample':[{'osm':str(a.loc[i,'source_id']),'ov':str(b.loc[j,'source_id']),'distance_m':round(d,1)} for d,i,j in matched[:25]],
            'warning':'Candidate geospatial identity links, NOT independent POI verifications.'}


def graph_quality(path):
    import networkx as nx
    if not Path(path).exists():return None
    G=nx.read_graphml(path)
    components=list(nx.weakly_connected_components(G))
    n=G.number_of_nodes()
    return {'nodes':n,'edges':G.number_of_edges(),'weak_components':len(components),
            'largest_weak_component_share':round(max([len(x) for x in components],default=0)/max(n,1),5)}


def raster_quality(path):
    from rasterio.io import DatasetReader
    import rasterio,numpy as np
    if not Path(path).exists():return None
    with rasterio.open(path) as ds:
        ar=ds.read(1,masked=True)
        vals=ar.compressed();vals=vals[np.isfinite(vals)&(vals>=0)]
        return {'crs':str(ds.crs),'width':ds.width,'height':ds.height,'nodata':ds.nodata,
                'valid_cells':len(vals),'positive_cells':int((vals>0).sum()),
                'sum_proxy':round(float(vals.sum()),2),'epoch':2020}


def audit_city(city,root,radius_m=2500):
    import geopandas as gpd
    lat,lon=CITIES[city];p=root/city;p.mkdir(exist_ok=True)
    recovery=osm_features_from_overpass(city,p,radius_m=radius_m) if not NO_NETWORK else {'action':'offline_audit_only'}
    a=clean_existing_osm(p/'osm_poi.geojson')
    raw=p/'overture_raw.geojson';b=None;taxonomy_stats={};raw_count=None
    if raw.exists():b,taxonomy_stats,raw_count=reclassify_overture(raw,p/'overture_poi_reclassified.geojson',lat,lon,radius_m)
    graph=graph_quality(p/'osm_walk.graphml')
    ghsl=raster_quality(p/'ghsl_pop_clip.tif')
    match=candidate_match(a,b) if a is not None and b is not None else None
    flags=[]
    if a is None:flags.append('OSM_POI_MISSING')
    if graph is None:flags.append('OSM_GRAPH_MISSING')
    if b is None:flags.append('OVERTURE_MISSING')
    if ghsl is None:flags.append('GHSL_MISSING')
    if graph and graph['largest_weak_component_share']<.75:flags.append('GRAPH_FRAGMENTED')
    if a is not None:
        counts_a=a.category.value_counts().to_dict()
        for cat in OVERTURE_STRICT:
            if counts_a.get(cat,0)<10:flags.append('OSM_'+cat.upper()+'_LOW_SAMPLE')
    else:counts_a={}
    if b is not None:
        counts_b=b.category.value_counts().to_dict()
        for cat in OVERTURE_STRICT:
            if counts_b.get(cat,0)<10:flags.append('OVERTURE_'+cat.upper()+'_LOW_SAMPLE')
    else:counts_b={}
    if ghsl and ghsl['valid_cells']==0:flags.append('GHSL_EMPTY')
    status='PASS_PROVISIONAL' if not flags else 'REVIEW_REQUIRED'
    report={'city':city,'created_utc':utc_now(),'status':status,'flags':flags,'collection':recovery,
            'scope':{'scoring_radius_m':radius_m,'osm_and_overture_halo_radius_m':radius_m+1600,
                     'population_mask_radius_m':radius_m,'citywide':False},
            'counts':{'overture_raw':raw_count,'overture_target':len(b) if b is not None else None,
                      'overture_by_category':counts_b,'overture_classification_reasons':taxonomy_stats,
                      'osm_target':len(a) if a is not None else None,'osm_by_category':counts_a},
            'network':graph,'ghsl_2020':ghsl,'candidate_identity_matching':match,
            'interpretation':'PASS_PROVISIONAL is structural QA only. No independently validated completeness, operating status or DRAV benefit.'}
    (p/'recovery_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report


def main(argv=None):
    global NO_NETWORK
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-zip',required=True)
    parser.add_argument('--output-dir',default='wp1_recovery')
    parser.add_argument('--offline-only',action='store_true')
    parser.add_argument('--radius-m',type=int,default=2500)
    a=parser.parse_args(argv);NO_NETWORK=a.offline_only
    root=Path(a.output_dir);data=verify_and_extract(a.input_zip,root)
    all_reports=[]
    for city in CITIES:
        print('\n=== RECOVERY/AUDIT',city,'===',flush=True)
        try:report=audit_city(city,data,a.radius_m)
        except Exception as e:
            report={'city':city,'status':'ERROR','error':str(e)}
            import traceback; traceback.print_exc()
        all_reports.append(report)
        print(' RESULT',city,report['status'],report.get('flags'),flush=True)
    with (root/'recovery_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['city','status','flags','osm','overture','graph_nodes','ghsl_sum_proxy','candidate_matches'])
        w.writeheader()
        for r in all_reports:
            w.writerow({'city':r['city'],'status':r['status'],'flags':';'.join(r.get('flags',[])),
                        'osm':r.get('counts',{}).get('osm_target'),
                        'overture':r.get('counts',{}).get('overture_target'),
                        'graph_nodes':(r.get('network') or {}).get('nodes'),
                        'ghsl_sum_proxy':(r.get('ghsl_2020') or {}).get('sum_proxy'),
                        'candidate_matches':(r.get('candidate_identity_matching') or {}).get('pairs')})
    with zipfile.ZipFile(root/'DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in data.rglob('*'):
            if file.is_file():z.write(file,arcname=str(file.relative_to(root)))
        z.write(root/'recovery_summary.csv',arcname='recovery_summary.csv')
    print('\nSUMMARY:',root/'recovery_summary.csv')
    print('EVIDENCE:',root/'DRAV15_WP1_RECOVERY_EVIDENCE_v1_2.zip')
    return all_reports

NO_NETWORK=False
if __name__=='__main__':main()
