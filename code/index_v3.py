"""Validate sharded episodes and construct a leak-free training index."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib, json, os, sys
import h5py, numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
OLD=Path(os.environ.get('EXP3_SOURCE_DATA',ROOT.parent.parent/'exp3_20261215/project/data')).resolve()

def read(path):
    return json.loads(Path(path).read_text())
def write(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)
def path_for(r):
    return OLD/'multitask_demonstrations.hdf5' if r['file']=='original' else DATA/r['file']
def originals():
    old=read(OLD/'multitask_manifest.json')
    train=set(read(OLD/'multitask_split.json')['train_episode_ids'])
    seen=set();rows=[]
    with h5py.File(OLD/'multitask_demonstrations.hdf5','r') as f:
        for item in old['episodes']:
            name=item['episode_id'];g=f['episodes'][name]
            key=hashlib.sha256(g['action'][:].tobytes()+g['state'][:].tobytes()).digest()
            if key in seen:continue
            seen.add(key)
            rows.append(dict(id=name,file='original',i=(item['seed']-1000)//100,seed=item['seed'],
                             split='train' if name in train else 'validation',suite=item['suite'],
                             variant=item['semantic_variant'],exclude=[],offset=None,steps=item['num_actions']))
    assert len(rows)==312 and sum(x['i']>=5 for x in rows)==12
    return rows
def valid_lengths(n,exclude):
    length=np.minimum(np.arange(n,0,-1),16)
    for idx in exclude:
        assert 0<=idx<n
        length[:idx+1]=np.minimum(length[:idx+1],np.arange(idx,-1,-1))
    return length
def build(mode):
    pilot=mode=='pilot'
    rows=originals()
    if pilot:
        rows=[r for r in rows if r['i']>=5 or r['seed']%100 in (0,1,50)]
        rows+=read(DATA/'pilot.json')
    else:
        rows+=read(DATA/'main_rows.json')
    if mode=='tune':rows+=read(DATA/'tune_rows.json')
    n=0; sum_x=np.zeros(16); sum_xx=sum_x.copy()
    ids=defaultdict(list); seeds=defaultdict(set); counts=defaultdict(Counter)
    signatures=set(); button_paths=defaultdict(list);delta=[]; gaps=[]; weak=[]
    layout_sets=defaultdict(set); starts=defaultdict(list)
    for r in rows:
        name=r['id'];split=r['split'];suite=r['suite']
        with h5py.File(path_for(r),'r') as f:
            g=f['episodes'][name]
            a=g['action'][:];s=g['state'][:];k=len(a)
            assert g.attrs['success'] and g.attrs['suite']==suite and g.attrs['seed']==r['seed']>10
            assert int(g.attrs['success_step'])==r['steps']==k<=600
            assert a.shape==(k,7) and s.shape==(k+1,9) and np.isfinite(s).all() and np.abs(a).max()<=1
            assert all(g[key].shape==(k+1,128,128,3) and g[key].dtype==np.uint8 for key in ('base_rgb','wrist_rgb'))
            signature=hashlib.sha256(a.tobytes()+s.tobytes()).hexdigest()
            assert signature not in signatures,('duplicate',name)
            signatures.add(signature);r['sha256_as']=signature
            r['instruction']=str(g.attrs['language'])
            ids[split].append(name);seeds[split].add(r['seed']);counts[split][suite]+=1
            length=valid_lengths(k,r['exclude'])
            assert sum(length==0)==len(r['exclude'])
            for idx in r['exclude']:
                assert np.all(np.arange(idx+1)+length[:idx+1]<=idx)
            if r['i']>=5:
                path=g['eef'][:] if 'eef' in g else np.load(DATA/'references'/f"{r['i']}.npy")
                for other,ep in button_paths[r['i']]:
                    t=min(len(path),len(other))
                    gap=float(np.linalg.norm(path[:t]-other[:t],axis=1).max()*1000)
                    gaps.append(gap)
                    if gap<.5:weak.append((ep,name,gap))
                button_paths[r['i']].append((path,name))
                if r['offset']:
                    assert r['delta_mm']>=.7
                    delta.append(r['delta_mm'])
                    layout_sets[split].add(json.dumps(r['offset'],sort_keys=True))
            elif r['i']<2 and r.get('job',{}).get('stage')=='main':
                starts[r['seed']].append((r['i'],g['base_rgb'][0].astype(np.int16)))
            if split=='train' and r.get('job',{}).get('stage')!='tune':
                x=np.column_stack((a,s[:-1]))[length>0].astype(float)
                n+=len(x);sum_x+=x.sum(0);sum_xx+=(x*x).sum(0)
    assert not seeds['train']&seeds['validation'] and not layout_sets['train']&layout_sets['validation']
    assert len(set(r['id'] for r in rows))==len(rows)
    for pair in starts.values():
        assert len(pair)==2 and pair[0][0]!=pair[1][0] and np.max(np.abs(pair[0][1]-pair[1][1]))<=1
    if not pilot:
        assert len(starts)==240 and len(ids['validation'])==250
        assert len(ids['train'])==(1610 if mode=='tune' else 1250)
        assert counts['validation']==dict(selected_object=100,push_can=30,left_right=60,button_sequence=60)
    mean=sum_x/n;std=np.maximum(np.sqrt(np.maximum(sum_xx/n-mean**2,0)),1e-3)
    stats=dict(action_mean=mean[:7].tolist(),action_std=std[:7].tolist(),state_mean=mean[7:].tolist(),state_std=std[7:].tolist(),valid_actions=n)
    if mode=='tune':assert stats==read(DATA/'main_index.json')['stats']
    report=dict(total=len(rows),unique=len(signatures),counts=counts,distinct_seeds=[len(seeds[s]) for s in ('train','validation')],
                paired_layouts=len(starts),valid_actions=n,masked=sum(len(r['exclude']) for r in rows),
                min_path_gap_mm=min(gaps),perturbation_range_mm=[min(delta),max(delta)],near_duplicate_pairs=weak)
    write(DATA/f'{mode}_audit.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)
    assert not weak,weak[:3]
    write(DATA/f'{mode}_index.json',dict(rows=rows,stats=stats))
    write(DATA/'multitask_split.json',{k+'_episode_ids':v for k,v in ids.items()})
if __name__=='__main__':build(sys.argv[1])
