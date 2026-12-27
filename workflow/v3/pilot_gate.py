import json,hashlib,shutil
import numpy as np
import h5py
from pathlib import Path
from collections import Counter,defaultdict
from experiment import RUN,PROJECT,write,read,digest,BASE
from itertools import combinations
data=PROJECT/'data'
rows=read(data/'pilot.json')
assert len(rows)==53
assert digest(BASE)=="ae2a25670b1764e53142bfb58a18d79ffaaff618b79d69380100cb1aab2a6059"
hashes=set(); paths=defaultdict(list); sizes=defaultdict(list)
for r in rows:
    assert r['replay_error'] and max(r['replay_error'][:2])<=1 and r['replay_error'][2]<=1e-6
    sizes[r['suite']].append((data/r['file']).stat().st_size)
    with h5py.File(data/r['file']) as f:
        ep=f['episodes'][r['id']]
        h=hashlib.sha256(ep['state'][:].tobytes()+ep['action'][:].tobytes()).hexdigest()
        assert h not in hashes
        hashes.add(h)
        if r['i']>=5:
            assert r['delta_mm']>=.7
            paths[r['i']].append(ep['eef'][:])
assert len(paths)==12 and all(len(v)==4 for v in paths.values())
gap=min(np.linalg.norm(a[:150]-b[:150],axis=1).max()*1000 for arr in paths.values() for a,b in combinations(arr,2))
assert gap>0.5
counts=dict(selected_object=480,push_can=120,left_right=240,button_sequence=348)
forecast=sum((counts[k]-len(v))*max(v) for k,v in sizes.items())
report=dict(count=len(rows),unique=len(hashes),min_path_gap_mm=float(gap),max_replay_rgb=max(max(r['replay_error'][:2]) for r in rows),max_state_error=max(r['replay_error'][2] for r in rows),forecast_remaining_GiB=forecast/2**30,free_GiB=shutil.disk_usage(data).free/2**30)
print(report)
assert report['free_GiB']>report['forecast_remaining_GiB']+9
write(RUN/'preflight_collection.json',report)
