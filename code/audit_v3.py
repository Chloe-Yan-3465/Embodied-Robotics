"""Regenerate individual near-duplicate recovery paths before admitting data."""
import sys
from collections import defaultdict
import numpy as np, h5py
from collect_v3 import DATA,read,save,run_job,frozen_hash_audit
from index_v3 import build

def audit(mode):
    assert frozen_hash_audit()['all_match']
    byvariant=defaultdict(list)
    for i in range(5,17):byvariant[i].append(np.load(DATA/'references'/f'{i}.npy'))
    if mode=='tune':
        for row in read(DATA/'main_rows.json'):
            if row['i']>=5:
                with h5py.File(DATA/row['file']) as h:byvariant[row['i']].append(h['episodes'][row['id']]['eef'][:])
    rows=read(DATA/f'{mode}_rows.json')
    for k,row in enumerate(rows):
        i=row['i']
        if i<5:continue
        for retry in range(10):
            with h5py.File(DATA/row['file']) as h:x=h['episodes'][row['id']]['eef'][:]
            def gap(y):
                n=min(len(x),len(y))
                return np.linalg.norm(x[:n]-y[:n],axis=1).max()*1000
            if min(map(gap,byvariant[i]))>=.5:break
            j=row['job']
            print('Rejected near-duplicate, resampling',row['id'],flush=True)
            row=run_job(dict(j,j=j['j']+300,seed=j['seed']+100000,audit=True))
            rows[k]=row
        else:raise RuntimeError('Failed to diversify demonstrations')
        byvariant[i].append(x)
    save(DATA/f'{mode}_rows.json',rows)
    build(mode)
    assert frozen_hash_audit()['all_match']
if __name__=='__main__':audit(sys.argv[1])
