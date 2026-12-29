"""Aerial phrase-grounded navigation research mock-up.

A reproducible *2.5D* aerial kinematic visual simulation (not AirSim, not an
UAV autopilot or pretrained CLIP model). Images are generated from a
synthetic city; altitude changes the field of view. The agent moves horizontally at a fixed altitude within each episode.

Research question: do an explicit road relation and persistent sighting memory
improve target acquisition under distractors and observation drop-outs?
"""
from __future__ import annotations
import argparse, csv, json, math, time
from datetime import date
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

WORLD=320; IMAGE=192; MAX_STEPS=46; STEP=23.0; ARRIVAL=14.0
CLR={"red":(205,67,69),"blue":(65,101,184),"green":(75,151,98),"gray":(145,147,151)}
SCENARIOS=('clear','distractors','occluded','altitude')
METHODS=('visual','spatial','memory','full')

@dataclass
class City:
    road_y:int
    objects:list[dict]
    target_id:int
    start:np.ndarray
    altitude:float
    scenario:str
    seed:int


def make_city(seed:int,scenario:str)->City:
    rng=np.random.default_rng(seed)
    ry=int(rng.integers(65,255))
    sign=int(rng.choice([-1,1]))
    target=np.array([int(rng.integers(60,261)), int(np.clip(ry+sign*32,30,290))],dtype=float)
    objs=[dict(id=0,xy=target.tolist(),color='red',height=int(rng.integers(16,41)),size=18)]
    nred={'clear':0,'distractors':3,'occluded':2,'altitude':2}[scenario]
    for j in range(nred):
        for _ in range(100):
            pt=np.array([rng.integers(25,296),rng.integers(24,297)],float)
            if abs(pt[1]-ry)>73 and np.linalg.norm(pt-target)>55 and all(np.linalg.norm(pt-np.array(o['xy']))>40 for o in objs):break
        objs.append(dict(id=len(objs),xy=pt.tolist(),color='red',height=int(rng.integers(12,43)),size=18))
    for j in range(13):
        for _ in range(100):
            pt=np.array([rng.integers(22,299),rng.integers(22,299)],float)
            if abs(pt[1]-ry)>23 and all(np.linalg.norm(pt-np.array(o['xy']))>28 for o in objs):break
        objs.append(dict(id=len(objs),xy=pt.tolist(),color=str(rng.choice(['blue','green','gray'])),height=int(rng.integers(8,51)),size=int(rng.integers(12,23))))
    for _ in range(300):
        start=np.array([rng.integers(25,295),rng.integers(25,295)],float)
        if np.linalg.norm(start-target)>118 and all(np.linalg.norm(start-np.array(o['xy']))>26 for o in objs):break
    altitude=155. if scenario!='altitude' else float(rng.choice([105,195,225]))
    return City(ry,objs,0,start,altitude,scenario,seed)


def fov_for_altitude(z:float)->float:
    return min(255.,max(110.,1.10*z))


def observe(city:City,position:np.ndarray,t:int)->tuple[np.ndarray,float]:
    """Top-down RGB orthographic image with height-dependent FOV and occlusions."""
    span=fov_for_altitude(float(position[2])); scale=IMAGE/span
    canvas = Image.new("RGB", (IMAGE, IMAGE), (222, 231, 224))
    draw = ImageDraw.Draw(canvas)
    def to_pix(xy):
        return tuple(np.rint((np.asarray(xy,float)-position[:2])*scale + IMAGE/2).astype(int).tolist())
    a=to_pix((0,city.road_y));b=to_pix((WORLD,city.road_y))
    lw=max(3,round(16*scale))
    draw.line([a, b], fill=(109, 110, 115), width=lw)
    draw.line([a, b], fill=(208, 208, 207), width=max(1, round(scale)))
    # Small 3D-ish visual cue: buildings are rectangles with drop shadows and roofs.
    for obj in city.objects:
        x,y=to_pix(obj['xy']); h=max(4,round(obj['size']*scale/2))
        if x < -h-10 or x > IMAGE+h+10 or y < -h-10 or y > IMAGE+h+10: continue
        shadow=max(1,round(obj['height']*.12*scale))
        draw.rectangle((x-h+shadow,y-h+shadow,x+h+shadow,y+h+shadow), fill=(115,121,119))
        draw.rectangle((x-h,y-h,x+h,y+h), fill=CLR[obj['color']], outline=(55,57,59), width=1)
    # Occluder may hide part or all of target on a subset of frames; does not
    # remove the underlying physical object or inform the navigation policy.
    if city.scenario=='occluded' and t%4 in (2,3):
        pt=to_pix(city.objects[0]['xy']); r=max(9,int(24*scale))
        draw.rectangle((pt[0]-r,pt[1]-r,pt[0]+r,pt[1]+r), fill=(107,139,107))
    img = np.asarray(canvas).copy()
    if city.scenario in ('distractors','altitude'):
        rng=np.random.default_rng(city.seed*191+t*13)
        noise=rng.normal(0,4 if city.scenario=='distractors' else 7,img.shape)
        img=np.clip(img.astype(np.float32)+noise,0,255).astype(np.uint8)
    return img,span


def detect_roofs(img:np.ndarray,position:np.ndarray,span:float)->list[dict]:
    x=img.astype(np.int16)
    mask=((x[:,:,0]>145)&(x[:,:,0]>1.50*x[:,:,1])&(x[:,:,0]>1.40*x[:,:,2])).astype(np.uint8)
    labels, num = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    pts=[]
    for i, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        component = labels[region] == i
        area = int(component.sum())
        if area < 32:
            continue
        yy, xx = np.nonzero(component)
        u, v = float(xx.mean() + region[1].start), float(yy.mean() + region[0].start)
        world=np.array([u-IMAGE/2,v-IMAGE/2])*span/IMAGE+position[:2]
        pts.append(dict(xy=world,appearance=min(1.,area/75.),pixels=area))
    return pts


def road_score(city:City,xy:np.ndarray,map_bias:float=0.0)->float:
    # An explicit compact 'map' of the road is used for spatial reasoning.
    # In the eventual model it must be inferred from frames, not privileged truth.
    return math.exp(-abs(float(xy[1])-city.road_y-map_bias)/47.)


def search_waypoints()->list[np.ndarray]:
    return [np.array(p,float) for p in [(82,84),(238,84),(238,238),(82,238),(160,160),(50,160),(270,160),(160,50),(160,270)]]


def navigate(city:City,method:str,return_trajectory:bool=False,road_map_bias:float=0.0)->dict:
    if method not in METHODS: raise ValueError(method)
    use_spatial=method in ('spatial','full')
    use_memory=method in ('memory','full')
    pos=np.array([*city.start,city.altitude],float); track=[pos.tolist()]
    seen=[]; distance=0.0; run_time=0.0; search_i=0
    stopped=False; final_target=None
    for t in range(MAX_STEPS):
        st=time.perf_counter();frame,span=observe(city,pos,t)
        candidates=detect_roofs(frame,pos,span)
        if use_memory:
            for c in candidates:
                close=[z for z in seen if np.linalg.norm(z['xy']-c['xy'])<19]
                if close:
                    z=min(close,key=lambda z:np.linalg.norm(z['xy']-c['xy']))
                    z['xy']=.65*z['xy']+.35*c['xy'];z['count']+=1;z['last']=t
                else:seen.append(dict(xy=c['xy'].copy(),appearance=c['appearance'],count=1,last=t))
            pool=seen
        else:pool=[dict(xy=c['xy'],appearance=c['appearance'],count=1,last=t) for c in candidates]
        if use_spatial:
            # Reject low-context candidates instead of terminating on a visibly
            # wrong building when the true target is outside the current FOV.
            pool=[c for c in pool if road_score(city,c['xy'],road_map_bias)>=0.27]
        if pool:
            def merit(c):
                s=.30*c['appearance']
                if use_spatial:s+=1.6*road_score(city,c['xy'],road_map_bias)
                if use_memory:s+=.20*min(c['count'],3)/3
                # Following a *visible* candidate prioritizes a target proximal to UAV.
                s-=.0008*np.linalg.norm(c['xy']-pos[:2])
                return s
            cand=max(pool,key=merit); waypoint=np.array(cand['xy'],float); final_target=waypoint
        else:
            waypoint=search_waypoints()[search_i%len(search_waypoints())]
        run_time+=time.perf_counter()-st
        delta=waypoint-pos[:2];norm=float(np.linalg.norm(delta))
        if norm<8 and not pool:
            search_i+=1;continue
        if norm<12 and pool:
            # Declare stop at *perceived* target, evaluate against ground truth.
            stopped = True
            break
        d=min(STEP,norm);pos[:2]+=delta*d/(norm+1.e-9)
        distance+=d;track.append(pos.tolist())
        if not pool and np.linalg.norm(pos[:2]-waypoint)<10:search_i+=1
    # Ground truth is used only after the policy has finished.
    truth=np.asarray(city.objects[city.target_id]['xy'], dtype=float)
    achieved = bool(stopped and final_target is not None
                    and np.linalg.norm(final_target-truth)<=ARRIVAL
                    and np.linalg.norm(pos[:2]-truth)<=ARRIVAL)
    shortest=max(float(np.linalg.norm(city.start-truth))-ARRIVAL,0)
    spl=float(achieved)*shortest/max(distance,shortest,1e-8)
    result=dict(scenario=city.scenario,seed=city.seed,method=method,success=int(achieved),spl=round(spl,5),
           final_distance=round(float(np.linalg.norm(pos[:2]-truth)),3),path_length=round(distance,3),
           n_steps=len(track)-1,decision_ms=round(run_time*1000/max(1,t+1),4),
           shortest_path=round(shortest,3))
    if return_trajectory:result.update(trajectory=track,city=city)
    return result


def aggregate(rows:list[dict])->dict:
    output={}
    for scenario in SCENARIOS:
        output[scenario]={}
        for method in METHODS:
            rr=[r for r in rows if r['scenario']==scenario and r['method']==method]
            output[scenario][method]={"n":len(rr),"success":sum(r['success'] for r in rr),
                 "sr":round(float(np.mean([r['success'] for r in rr])),4),
                 "spl":round(float(np.mean([r['spl'] for r in rr])),4),
                 "distance_error":round(float(np.mean([r['final_distance'] for r in rr])),2),
                 "path_length":round(float(np.mean([r['path_length'] for r in rr])),2),
                 "decision_ms":round(float(np.mean([r['decision_ms'] for r in rr])),3)}
    return output


def paired_ci(rows:list[dict],a:str='full',b:str='visual',replicates:int=3000,seed:int=120)->dict:
    """Paired bootstrap across scene seeds; exploratory confidence intervals."""
    d={(r['scenario'],r['seed'],r['method']):r for r in rows}
    pairs=[]
    for sc in SCENARIOS:
        for k,sd,m in d:
            if k==sc and m==a and (k,sd,b) in d:
                pairs.append((d[k,sd,a]['success']-d[k,sd,b]['success'],d[k,sd,a]['spl']-d[k,sd,b]['spl']))
    v=np.asarray(pairs,float);rng=np.random.default_rng(seed)
    if not len(v):return {}
    idx=rng.integers(0,len(v),size=(replicates,len(v)))
    bmeans=v[idx].mean(axis=1)
    return {"n_pairs":len(v),"delta_sr":round(float(v[:,0].mean()),4),
     "sr_ci95":[round(float(x),4) for x in np.quantile(bmeans[:,0],[.025,.975])],
     "delta_spl":round(float(v[:,1].mean()),4),
     "spl_ci95":[round(float(x),4) for x in np.quantile(bmeans[:,1],[.025,.975])],
     "note":"Exploratory paired bootstrap on same synthetic scene seeds; not generalization evidence."}


def experiment(per_scenario:int,seed:int,out:Path)->dict:
    if per_scenario < 1:
        raise ValueError("per_scenario must be positive")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s_idx,s in enumerate(SCENARIOS):
        for i in range(per_scenario):
            world=make_city(seed+s_idx*100000+i,s)
            for method in METHODS:rows.append(navigate(world,method))
    with (out/'episodes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report=dict(meta={"date":date.today().isoformat(),"seed":seed,"per_scenario":per_scenario,"total_runs":len(rows),
     "environment":"synthetic 2.5D aerial city RGB with 3D waypoint coordinates, no physics; ground-truth road relation provided to spatial scoring",
     "baseline":"red rooftop segmentation; proposed: hand-crafted relation + persistent sightings; no pretrained multimodal model"},
     scenarios=aggregate(rows),paired_bootstrap=paired_ci(rows))
    (out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,default=20);parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--out',type=Path,default=Path('results'))
    a=parser.parse_args();print(json.dumps(experiment(a.n,a.seed,a.out),ensure_ascii=False,indent=2))
