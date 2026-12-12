"""Summarize a fixed navigation benchmark; requires Python standard library only."""
import argparse, csv, json, math, statistics as st
from pathlib import Path
from collections import Counter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    args=p.parse_args(); root=args.run_dir
    manifest=json.loads((root/'manifest.json').read_text()); tasks=manifest['trials']
    ids=[t['trial_id'] for t in tasks]
    if not ids or len(set(ids))!=len(ids): raise ValueError('Invalid manifest IDs')
    actual={f.stem for f in (root/'JSON').glob('*.json')}
    if actual!=set(ids): raise ValueError(f'Missing: {set(ids)-actual}; unexpected: {actual-set(ids)}')
    rows=[]
    for t in tasks:
        r=json.loads((root/'JSON'/f"{t['trial_id']}.json").read_text())
        for k in ('trial_id','goal_name','navigation_seed','goal_radius'):
            if r[k]!=t[k]: raise ValueError(f'{t["trial_id"]}: mismatch {k}')
        for rk,tk in [('start_location','start'),('goal_location','goal_location')]:
            if math.dist(r[rk],t[tk])>1e-6: raise ValueError(f'{t["trial_id"]}: mismatch {rk}')
        L=float(t['optimal_path_distance']); P=float(r['total_distance_traveled']); elapsed=float(r['total_time_secs'])
        if not all(map(math.isfinite,(L,P,elapsed))) or L<=0 or P<0 or elapsed<0: raise ValueError('Invalid metrics')
        if abs(float(r['optimal_path_distance'])-L)>0.005001: raise ValueError('Reference distance mismatch')
        s=r['success']; d=math.dist(r['final_location'],t['goal_location'])
        if type(s) is not bool or s!=r['goal_reached'] or s!=(r['termination_reason']=='goal_reached') or abs(d-r['final_goal_distance'])>1e-5 or s!=(d<=t['goal_radius']+1e-6): raise ValueError(f'{t["trial_id"]}: inconsistent termination')
        rows.append(dict(trial_id=t['trial_id'],goal=t['goal_name'],success=int(s),reference_m=L,path_m=P,path_ratio=P/L,spl=int(s)*L/max(L,P),time_s=elapsed,collisions=r['collision_count'],final_distance_m=d,minimum_distance_m=r['minimum_goal_distance'],termination=r['termination_reason']))
    def summary(name, rs):
        n=len(rs); k=sum(r['success'] for r in rs); q=k/n; z=1.95996398454; den=1+z*z/n; center=(q+z*z/(2*n))/den; half=z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
        ok=[r for r in rs if r['success']]; dist=sum(r['path_m'] for r in rs); collisions=sum(r['collisions'] for r in rs)
        return dict(goal=name,trials=n,successes=k,success_rate=q,wilson_low=max(0,center-half),wilson_high=min(1,center+half),mean_spl=st.mean(r['spl'] for r in rs),mean_success_path_ratio=st.mean(r['path_ratio'] for r in ok) if ok else None,median_success_path_ratio=st.median(r['path_ratio'] for r in ok) if ok else None,mean_success_time_s=st.mean(r['time_s'] for r in ok) if ok else None,mean_all_time_s=st.mean(r['time_s'] for r in rs),collisions=collisions,collisions_per_m=collisions/dist if dist else None,mean_final_distance_m=st.mean(r['final_distance_m'] for r in rs),termination_counts=dict(Counter(r['termination'] for r in rs)))
    summaries=[summary('overall',rows)]+[summary(g,[r for r in rows if r['goal']==g]) for g in sorted({r['goal'] for r in rows})]
    out=root/'aggregate'; out.mkdir(exist_ok=True)
    for name,data in [('trials',rows),('summary',summaries)]:
        with (out/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (out/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False))
    print(json.dumps(summaries,indent=2,allow_nan=False))
if __name__=='__main__': main()
