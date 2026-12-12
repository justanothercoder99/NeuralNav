#!/usr/bin/env python3
"""Offline learning-phase PC analysis. Run on trusted local pickle files only."""
import argparse
import csv
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    with path.open('rb') as f:
        return np.asarray(pickle.load(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def analyze(hmaps, out, bin_size=.5, min_samples=5, eps=1e-6):
    out.mkdir(parents=True, exist_ok=True)
    loc = load(hmaps / 'hmap_loc.pkl')
    if loc.ndim != 2 or loc.shape[1] != 3 or not len(loc) or not np.isfinite(loc).all():
        raise ValueError(f'Invalid location history: {loc.shape}')
    xy = loc[:, [0, 2]]
    side = round(20 / bin_size)
    if not np.isclose(side * bin_size, 20):
        raise ValueError('Bin size must divide 20 m evenly')
    if (np.abs(xy) > 10 + 1e-6).any():
        raise ValueError('Position outside expected 20x20 m world')
    ij = np.clip(np.floor((xy + 10)/bin_size).astype(int), 0, side-1)
    ids = ij[:, 0]*side + ij[:, 1]
    nbin = side**2
    counts = np.bincount(ids, minlength=nbin)
    keep = counts >= min_samples
    if keep.sum() < 2:
        raise ValueError('Fewer than two sufficiently sampled bins')
    coords = (np.column_stack(np.unravel_index(np.arange(nbin), (side,side)))+.5)*bin_size-10
    print(f'Rows: {len(loc):,}; visited bins: {(counts>0).sum()}/{nbin}; bins with >= {min_samples} samples: {keep.sum()}')
    fig, ax = plt.subplots(); im = ax.imshow(np.log1p(counts.reshape(side,side).T), origin='lower', extent=(-10,10,-10,10)); ax.set(xlabel='X (m)', ylabel='Z (m)', title='Learning-phase occupancy (log1p samples)'); fig.colorbar(im, ax=ax); fig.savefig(out/'occupancy.png', dpi=160); plt.close(fig)
    summaries=[]; curves=[]; fields=[]
    fig, ax = plt.subplots(figsize=(8,5))
    for scale, name, dim in [(0,'small',2000),(1,'medium',1000),(2,'large',500)]:
        p = load(hmaps / f'hmap_pcn_scale_{scale}.pkl')
        if p.shape != (len(loc),dim):
            raise ValueError(f'{name}: expected {(len(loc),dim)}, got {p.shape}; do not truncate histories silently')
        sums=np.zeros((nbin,dim),np.float64); active=np.zeros(dim,bool); silent=0; strong=0; nonzero=0
        silent_bins=np.zeros(nbin,dtype=np.int64)
        for start in range(0,len(p),4096):
            a=p[start:start+4096]; b=ids[start:start+4096]
            if not np.isfinite(a).all() or np.min(a)<-eps:
                raise ValueError(f'{name}: nonfinite or negative PC activity')
            a=np.maximum(a,0); peak=a.max(axis=1); live=peak>=eps
            active |= (a>=eps).any(axis=0)
            silent += int((~live).sum()); nonzero += int((a>=eps).sum())
            strong += int(((a>=.5*peak[:,None]) & live[:,None] & (a>0)).sum())
            np.add.at(sums,b,a); np.add.at(silent_bins,b,(~live).astype(int))
        del p
        means=sums[keep]/counts[keep,None]; c=coords[keep]
        mass=means.sum(axis=0); valid=mass>0
        center=(means[:,valid].T@c)/mass[valid,None]
        radius=np.sqrt(np.maximum(0,(means[:,valid].T@(c*c).sum(axis=1))/mass[valid]-(center*center).sum(axis=1)))
        for cell, ctr, r in zip(np.flatnonzero(valid),center,radius):
            fields.append(dict(scale=name,cell=int(cell),center_x=ctr[0],center_z=ctr[1],rms_radius_m=r))
        norm=np.linalg.norm(means,axis=1); live_bins=means.max(axis=1)>=eps
        u=means[live_bins]/norm[live_bins,None]; cc=c[live_bins]
        i,j=np.triu_indices(len(u),1)
        sim=np.clip((u@u.T)[i,j],0,1); dist=np.linalg.norm(cc[i]-cc[j],axis=1)
        far=dist>=5
        summaries.append(dict(scale=name,samples=len(loc),cells=dim,ever_active_cells=int(active.sum()),silent_sample_pct=100*silent/len(loc),mean_active_pct=100*nonzero/(len(loc)*dim),mean_half_peak_active_pct=100*strong/(len(loc)*dim),visited_bins=int((counts>0).sum()),eligible_bins=int(keep.sum()),silent_eligible_bins=int((~live_bins).sum()),median_field_rms_radius_m=float(np.median(radius)) if len(radius) else np.nan,far_pairs=int(far.sum()),far_mean_cosine=float(sim[far].mean()) if far.any() else np.nan,far_p95_cosine=float(np.percentile(sim[far],95)) if far.any() else np.nan,far_high_similarity_pct=float(100*(sim[far]>=.8).mean()) if far.any() else np.nan))
        xs=[]; ys=[]
        for low in np.arange(0,29,.5):
            sel=(dist>=low)&(dist<low+.5)
            if sel.any():
                avg=float(sim[sel].mean()); xs.append(low+.25); ys.append(avg)
                curves.append(dict(scale=name,distance_low_m=low,distance_high_m=low+.5,pairs=int(sel.sum()),mean_cosine=avg,p95_cosine=float(np.percentile(sim[sel],95))))
        ax.plot(xs,ys,label=name)
        f,a=plt.subplots(); v=np.full(nbin,np.nan); v[keep]=silent_bins[keep]/counts[keep]; im=a.imshow(v.reshape(side,side).T,origin='lower',extent=(-10,10,-10,10),vmin=0,vmax=1); a.set(xlabel='X (m)',ylabel='Z (m)',title=f'{name}: fraction of silent samples'); f.colorbar(im,ax=a); f.savefig(out/f'silent_{name}.png',dpi=160); plt.close(f)
        print(summaries[-1], flush=True)
    ax.set(xlabel='Distance between bin centers (m)',ylabel='Mean population cosine similarity',ylim=(0,1),title='Learning-phase spatial similarity'); ax.legend(); fig.tight_layout(); fig.savefig(out/'similarity_vs_distance.png',dpi=180); plt.close(fig)
    write_csv(out/'spatial_summary.csv',summaries)
    if curves: write_csv(out/'similarity_vs_distance.csv',curves)
    if fields: write_csv(out/'place_field_centers.csv',fields)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hmaps',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--bin-size',type=float,default=.5)
    parser.add_argument('--min-samples',type=int,default=5)
    args=parser.parse_args()
    if args.bin_size<=0 or args.min_samples<1: parser.error('positive bin size and min samples required')
    analyze(args.hmaps,args.output_dir,args.bin_size,args.min_samples)
