"""Inspect the trusted course archives one storage block at a time."""
from pathlib import Path
import hashlib
import zipfile,pickle,collections,numpy as np, json
class Reader(pickle.Unpickler):
 def persistent_load(self,p):return p
 def find_class(self,m,n):
  if m=='torch':return n
  if m=='torch._utils':return lambda st,off,shape,stride,*a:(st[2],shape,st[1])
  assert m in ('numpy','numpy._core.multiarray','collections','_codecs')
  return super().find_class(m,n)
def get(f):
 z=zipfile.ZipFile(f);p=z.namelist()[0].split('/')[0];d=Reader(z.open(p+'/data.pkl')).load()
 return z,p,d

from experiment import RUN,read,write,digest
v=RUN.parent/'exp3_20261216_v3'
base=RUN/'project/checkpoints/minivla_base.pt'
assert digest(base)==digest(RUN.parent.parent/'EmbodiedRobotics-Exp3/checkpoints/minivla_base.pt')
report={}
def diff(left,right):
    x,y=[d[2]['model_state_dict'] for d in (left,right)]
    assert x.keys()==y.keys() and all(x[k][1:]==y[k][1:] for k in x)
    groups=collections.defaultdict(lambda:[0,0,0.,0.])
    for k in x:
        if k.endswith('num_batches_tracked'):continue
        group='.'.join(k.split('.')[:2]) if k.startswith('observation_encoder.') else 'action'
        if k.endswith(('running_mean','running_var')):group+='.'+k.split('.')[-1]
        if '.stages.3.' in k or '.pooler.' in k:group='unused_output.'+group
        r=groups[group]
        with left[0].open(left[1]+'/data/'+x[k][0]) as f,right[0].open(right[1]+'/data/'+y[k][0]) as g:
            while True:
                a,b=[np.frombuffer(t.read(262144),dtype='<f4') for t in (f,g)]
                if not a.size:break
                assert np.isfinite(b).all()
                r[0]+=len(a);r[1]+=int(np.count_nonzero(a!=b));r[2]+=float(a@a);r[3]+=float((a-b)@(a-b))
    return {k:dict(n=n,changed=c,relative_l2=(d/h)**.5 if h else None) for k,(n,c,h,d) in groups.items()}
for tag,file,initial in [('60K',v/'training/main/diagnostic.pt',base),('80K',v/'training/main/step_80000.pt',base),('105K',v/'training/main/step_105000.pt',base),('tune24K',v/'training/tune/step_24000.pt',v/'training/main/step_80000.pt')]:
    src,ck=get(initial),get(file)
    assert ck[2]['training_config']['source_sha256']==digest(initial)
    stats=read(RUN/'project/data/main_index.json')['stats']
    assert all(np.allclose(x,stats[k]) for k,x in ck[2]['normalization_stats'].items())
    report[tag]=dict(source=digest(initial),sha=digest(file),step=ck[2]['optimizer_step'],base_step=ck[2]['source_pretrained_step'],keys=len(ck[2]['model_state_dict']),delta=diff(src,ck))
assert report['80K']['sha']==digest(RUN.parent.parent/'EmbodiedRobotics_Experiment3_Submission_V3/models/minivla_final.pt')
write(RUN/'reports/weights.json',report)
