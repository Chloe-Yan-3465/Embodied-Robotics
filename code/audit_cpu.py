"""Read one demonstration at a time. No rendering, training, or torch."""
import collections as co
import numpy as np, h5py, json, hashlib
from index_v3 import ROOT, OLD, read, write, valid_lengths
from phases_v4 import labels,weights,runs
V3=ROOT.parent.parent/'exp3_20261216_v3'
OUT=ROOT.parent/'reports'
def run():
    groups={};stats=co.defaultdict(co.Counter);cases=[];seen=set()
    rows=read(V3/'project/data/tune_index.json')['rows']
    for row in rows:
        file=OLD/'multitask_demonstrations.hdf5' if row['file']=='original' else V3/'project/data'/row['file']
        with h5py.File(file) as h:
            g=h['episodes'][row['id']]
            a,s=g['action'][:],g['state'][:]
            sig=hashlib.sha256(a.tobytes()+s.tobytes()).hexdigest()
            assert sig==row['sha256_as'] and sig not in seen
            seen.add(sig)
            i=row['i'];n=len(a);good=valid_lengths(n,row['exclude'])>0
            src='extra' if row.get('job',{}).get('stage')=='tune' else row['split']
            k=src+'/'+row['suite'];z=stats[k];v=np.linalg.norm(a[:,:3],axis=1)
            static=v<1e-6
            z.update(episodes=1,valid=int(good.sum()),zero=int((static&good).sum()),masked=int((~good).sum()))
            if i in (0,1,3,4):
                z['open_command_after_close']+=int(np.any(np.diff(a[:,6])<0))
                z['final_fingers_ge_003']+=int(np.min(s[-1,-2:])>=.03)
            l=labels(a,i);w=weights(a,i)
            for phase in np.unique(l):
                mask=(phase==l)&good
                if not mask.any():continue
                q=stats[k+'/'+phase]
                q.update(valid=int(mask.sum()),zero=int((static&mask).sum()),translation_sum=float(v[mask].sum()),weight_sum=float(w[mask].sum()))
            for lo,hi in runs(static&good):
                if hi-lo<5:continue
                z['long_runs']+=1;z['max_run']=max(z['max_run'],int(hi-lo))
                if hi>=n or not good[hi] or v[hi]<.02:continue
                gap=float(np.linalg.norm(s[hi]-s[hi-1]))
                if gap<.002:
                    z['near_state_switch']+=1
                    if i>=5 and row['file']=='original':
                        rgb=[float(np.abs(np.diff(g[key][hi-1:hi+1].astype('i2'),axis=0)).mean()) for key in ('base_rgb','wrist_rgb')]
                        cases.append(dict(id=row['id'],t=int(hi),state_gap=gap,rgb_mae=rgb,translation=float(v[hi])))
            j=int(n//2)
            im=g['base_rgb'][j]
            z['state_norm_sum']+=float(np.linalg.norm(s[j]))
            z['midimage_std_sum']+=float(im.std())
            if 'eef' in g:z['path_m_sum']+=float(np.linalg.norm(np.diff(g['eef'][:],axis=0),axis=1).sum())
            if src=='train' and row['file']=='original' and i>=5:
                groups[str(i)]=[int(t) for t in (95,100,103,104) if static[t]]
    assert len(seen)==1644
    write(OUT/'demonstrations.json',dict(unique=len(seen),by_phase=dict(stats),switches=cases,canonical_zero=groups))
    for k,q in stats.items():
        if k.count('/')==1:print(k,dict(q),flush=True)
    for mode in ('main','tune'):
        scores=[]
        for r in read(V3/(mode+'_candidates.json')):
            ev=read(V3/'evaluation'/mode/str(r['epoch_step'])/'multitask_results.json')
            assert ev['evaluation_config']['checkpoint_sha256']==r['sha256']
            b=[x for x in ev['results'] if x['suite']=='button_sequence']
            scores.append(dict(step=r['epoch_step'],mean=r['mean'],first=sum(x['task_state']['sequence_progress']>0 for x in b),
                second=sum(x['success'] for x in b),failures=dict(co.Counter((x['failure_reason'] or 'ok').split(':')[0] for x in b))))
        write(OUT/(mode+'_history.json'),scores)
if __name__=='__main__':run()
