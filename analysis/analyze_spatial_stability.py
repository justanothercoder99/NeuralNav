"""CPU-only analysis of aligned frozen exploration histories (trusted pickles only)."""
import argparse
import csv
import itertools
import pickle
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def load(path):
    with path.open('rb') as f:
        return np.asarray(pickle.load(f))


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose(pairs, cap, rng):
    if len(pairs) > cap:
        return pairs[rng.choice(len(pairs), cap, replace=False)]
    return pairs


def analyze(root, out, radius=.25, gap=157, cap=20000, seed=42, eps=1e-6):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    loc = load(root / 'hmap_loc.pkl')
    hd = load(root / 'hmap_hdn.pkl')
    if loc.ndim != 2 or loc.shape[1] != 3 or hd.shape != (len(loc), 8):
        raise ValueError(f'Unexpected history shapes: {loc.shape}, {hd.shape}')
    if not np.isfinite(loc).all() or not np.isfinite(hd).all():
        raise ValueError('Nonfinite position or HD data')
    n = len(loc)
    xy = loc[:, [0, 2]]
    phi = np.arange(8) * 2*np.pi/8
    basis = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    vec = hd @ basis / 4
    valid = (np.abs(np.linalg.norm(vec, axis=1)-1) < .01) & (np.max(np.abs(hd-vec@basis.T), axis=1)<.01)
    if not valid.all():
        raise ValueError(f'{(~valid).sum()} invalid HD rows; inspect logging before analysis')
    heading = np.degrees(np.arctan2(vec[:,1], vec[:,0])) % 360
    def geometry(p):
        i,j = p.T
        return np.linalg.norm(xy[i]-xy[j], axis=1), np.abs((heading[i]-heading[j]+180)%360-180)
    # Exact local candidates, excluding nearby-in-time rows. Chunk queries to limit temporary memory.
    tree = cKDTree(xy)
    chunks = []
    for start in range(0,n,512):
        for i, neighbors in enumerate(tree.query_ball_point(xy[start:start+512], radius), start):
            j = np.asarray(neighbors, dtype=np.int64)
            j = j[j-i>=gap]
            if len(j):
                chunks.append(np.column_stack((np.full(len(j),i),j)))
    local = np.concatenate(chunks) if chunks else np.empty((0,2), dtype=int)
    if not len(local):
        raise ValueError('No eligible revisit pairs')
    d,h = geometry(local)
    groups=[]
    # Match spatial offset more closely by stratifying each heading group into two distance bands.
    for lo,hi in [(0,radius/2),(radius/2,radius)]:
        for a,b in [(0,45),(45,90),(90,135),(135,180)]:
            mask=(d>=lo)&((d<=hi) if hi==radius else (d<hi))&(h>=a)&((h<=b) if b==180 else (h<b))
            candidates=local[mask]
            groups.append(('revisit',lo,hi,a,b,len(candidates),choose(candidates,cap,rng)))
    # Random distant control pairs, same heading bins; not an exhaustive enumeration.
    p=rng.integers(0,n,size=(max(200000,cap*20),2)); p.sort(axis=1); p=np.unique(p,axis=0)
    d,h=geometry(p)
    for a,b in [(0,45),(45,90),(90,135),(135,180)]:
        candidates=p[(d>=5)&(p[:,1]-p[:,0]>=gap)&(h>=a)&((h<=b) if b==180 else (h<b))]
        groups.append(('distant',5,float('inf'),a,b,len(candidates),choose(candidates,cap,rng)))
    rows=[]; silence=[]; pairdata=[]
    for k,(kind,lo,hi,a,b,count,pairs) in enumerate(groups):
        np.save(out/f'pairs_{k:02d}.npy',pairs)
    for scale,name in enumerate(('small','medium','large')):
        act=load(root/f'hmap_pcn_scale_{scale}.pkl').astype(np.float32,copy=False)
        if act.shape!=(n,(2000,1000,500)[scale]):
            raise ValueError(f'Unexpected {name} PC history shape {act.shape}')
        if not np.isfinite(act).all() or np.any(act<0):
            raise ValueError(f'Invalid {name} PC activity')
        peak=act.max(axis=1); silent=peak<eps; silence.append(silent)
        for k,(kind,lo,hi,a,b,count,pairs) in enumerate(groups):
            i,j=pairs.T; good=~(silent[i]|silent[j]); ds,hs=geometry(pairs)
            cos=[]; jac=[]; agree=[]
            for start in range(0,int(good.sum()),512):
                ii=i[good][start:start+512]; jj=j[good][start:start+512]
                x,y=act[ii],act[jj]
                cos.extend(np.clip(np.einsum('ij,ij->i',x,y)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)),0,1))
                xb=x>=.5*peak[ii,None]; yb=y>=.5*peak[jj,None]
                jac.extend((xb&yb).sum(1)/(xb|yb).sum(1))
                agree.extend(x.argmax(1)==y.argmax(1))
            def mean(x): return float(np.mean(x)) if len(x) else float('nan')
            def median(x): return float(np.median(x)) if len(x) else float('nan')
            rows.append(dict(scale=name,group=k,kind=kind,distance_lo=lo,distance_hi=hi,heading_lo=a,heading_hi=b,candidate_pairs=count,sampled_pairs=len(pairs),unique_observations=len(np.unique(pairs)),valid_pairs=int(good.sum()),mean_distance=mean(ds),mean_heading_difference=mean(hs),any_silent_fraction=mean(~good),both_silent_fraction=mean(silent[i]&silent[j]),mean_cosine=mean(cos),median_cosine=median(cos),mean_jaccard=mean(jac),median_jaccard=median(jac),dominant_agreement=mean(agree)))
        del act
    s=np.stack(silence,axis=1)
    for flags in itertools.product([False,True],repeat=3):
        count=int(np.all(s==flags,axis=1).sum())
        pairdata.append(dict(small_silent=int(flags[0]),medium_silent=int(flags[1]),large_silent=int(flags[2]),samples=count,fraction=count/n))
    write(out/'stability_summary.csv',rows); write(out/'joint_silence.csv',pairdata)
    print(f'{n} aligned samples; {len(local)} eligible revisit pairs; all HD rows validated.')
    for r in rows:
        print(r['scale'],r['kind'],r['distance_lo'],r['heading_lo'],r['sampled_pairs'],round(r['mean_cosine'],4),round(r['mean_jaccard'],4))
    print(f'Results: {out}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hmaps',type=Path,required=True); p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--radius',type=float,default=.25); p.add_argument('--min-row-gap',type=int,default=157)
    p.add_argument('--max-pairs',type=int,default=20000); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); analyze(a.hmaps,a.output_dir,a.radius,a.min_row_gap,a.max_pairs,a.seed)
