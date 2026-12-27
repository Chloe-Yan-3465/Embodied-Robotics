"""Frame cache and deterministic stratified sampling. Keep perturbations out of targets."""
import random
from collections import defaultdict
import numpy as np
import torch
import h5py
from index_v3 import DATA, read, path_for, valid_lengths
from training.downstream_dataset import IMAGE_MEAN, IMAGE_STD

QUOTAS=(10,10,8,6,6)+12*(2,)
class FrameBank:
    def __init__(self,mode,tokenizer,stats):
        self.rows=read(DATA/f'{mode}_index.json')['rows']
        self.groups=defaultdict(list)
        self.extra=[];self.validation=[];self.val_suites=[]
        self.canonical={};self.groups_by_id={}
        self.mean=torch.tensor(IMAGE_MEAN,device='cuda')
        self.std=torch.tensor(IMAGE_STD,device='cuda')
        self.ids=[];self.attn=[];self.actions=[];self.states=[];self.ends=[]
        self.paired={}
        size=sum(r['steps'] if r['split']=='train' else 32 for r in self.rows)
        self.images=np.empty((size,2,128,128,3),dtype=np.uint8)
        print('Host image cache GiB',self.images.nbytes/2**30,flush=True)
        pos=0;off=0
        texts=sorted(set(r['instruction'] for r in self.rows))
        tokens=tokenizer(texts,padding='max_length',max_length=32,truncation=True,return_tensors='pt')
        assert len(set(tuple(x) for x in tokens.input_ids.tolist()))==17
        self.tokens={k:tokens[k].to('cuda') for k in ('input_ids','attention_mask')}
        self.metadata=[];self.masked=set()
        for ix,r in enumerate(self.rows):
            with h5py.File(path_for(r),'r') as f:
                ep=f['episodes'][r['id']]
                a=ep['action'][:];s=ep['state'][:-1]
                k=len(a);lengths=valid_lengths(k,r['exclude'])
                good=np.flatnonzero(lengths>0)
                t=good[np.linspace(0,len(good)-1,32,dtype=int)] if r['split']=='validation' else np.arange(k)
                for cam,key in enumerate(('base_rgb','wrist_rgb')):
                    self.images[pos:pos+len(t),cam]=ep[key][:k][t]
                self.actions.append(a);self.states.append(s[t])
                self.metadata.append(np.column_stack((off+t,lengths[t],np.full(len(t),texts.index(r['instruction'])))))
                self.masked.update(off+idx for idx in r['exclude'])
                if r['split']=='validation':
                    self.validation.extend(range(pos,pos+len(t)))
                    self.val_suites.extend([r['suite']]*len(t))
                else:
                    changes=np.flatnonzero(np.diff(a[:,6]))+1
                    if r['i']>=5:
                        critical=np.r_[np.arange(0,36),np.arange(90,124)]
                        if r['file']=='original':self.canonical[r['i']]=pos
                    else:
                        critical=np.concatenate([np.arange(i-16,i+10) for i in changes]) if len(changes) else np.array([],int)
                    corrective=np.array([i+j for i in r['exclude'] for j in range(1,13)],int)
                    critical=np.intersect1d(critical,good);corrective=np.intersect1d(corrective,good)
                    group=(good+pos,critical+pos,corrective+pos)
                    if r.get('job',{}).get('stage')=='tune':self.extra.append(group)
                    else:
                        self.groups[r['i']].append(group)
                        if r['i']<2 and r['file']!='original':self.paired.setdefault(r['seed'],{})[r['i']]=group
                pos+=len(t);off+=k
            if (ix+1)%250==0: print('cached',ix+1,flush=True)
        assert size==pos and len(self.canonical)==12
        self.paired=list(self.paired.values())
        meta=np.concatenate(self.metadata)
        # Ensure there is no path from any example to a synthetic action.
        mask=np.zeros(off+16,int)
        if self.masked:mask[list(self.masked)]=1
        cum=np.r_[0,np.cumsum(mask)]
        assert (cum[meta[:,0]+meta[:,1]]==cum[meta[:,0]]).all()
        self.meta=torch.from_numpy(meta).cuda()
        self.actions=stats.normalize_action(torch.from_numpy(np.concatenate(self.actions)).cuda())
        self.states=stats.normalize_state(torch.from_numpy(np.concatenate(self.states)).cuda())
        self.h=torch.arange(16,device='cuda')
        self.pairs=[]
        for i in range(5,17):
            for j in range(i+1,17):
                phase=104 if (i-5)//3==(j-5)//3 else 0
                x=self.canonical[i]+phase;y=self.canonical[j]+phase
                assert np.max(np.abs(self.images[x].astype('i2')-self.images[y]))<=1
                assert torch.allclose(self.states[x],self.states[y],atol=2e-5)
                first,second=self.meta[[x,y],0]
                if torch.linalg.vector_norm(self.actions[first:first+16,:3]-self.actions[second:second+16,:3])>.01:
                    self.pairs.append((x,y,phase))
        assert len(self.pairs)>24 and any(row[2] for row in self.pairs)
        print('valid instruction contrasts',len(self.pairs),flush=True)
    def sample(self,step,tune=False):
        # Stateless step-indexed sampler. Replaying an optimizer step reproduces its exact batch.
        rng=random.Random(711112+step+int(tune)*1000000)
        def pick(group):
            normal,critical,correction=group
            if len(correction) and rng.random()<.35:return rng.choice(correction)
            return rng.choice(critical if len(critical) and rng.random()<.45 else normal)
        batch=[]
        for _ in range(5):
            pair=rng.choice(self.paired);idx=rng.choice(range(0,26))
            batch.extend([g[0][idx] for g in (pair[0],pair[1])])
        for i,n in enumerate(QUOTAS[:5]):
            batch.extend(pick(rng.choice(self.groups[i])) for _ in range(n-(5 if i<2 else 0)))
        for i in range(5,17):
            # Shared observations contrast the two decision points across instructions.
            t=rng.choice([0,0,12,24,30]) if step%2 else rng.choice([95,100,103,104])
            batch.extend([self.canonical[i]+t,pick(rng.choice(self.groups[i]))])
        assert len(batch)==64
        if tune:
            batch=rng.sample(batch,32)+[pick(rng.choice(self.extra)) for _ in range(32)]
        rng.shuffle(batch)
        return np.asarray(batch,dtype='int64')
    def batch(self,indices):
        frames=torch.from_numpy(self.images[indices]).to('cuda',non_blocking=True)
        rgb=(frames.float()/255.-self.mean)/self.std
        idx=torch.as_tensor(indices,device='cuda',dtype=torch.long)
        start,length,word=self.meta[idx].T
        offsets=torch.minimum(self.h[None,:],length[:,None]-1)
        return dict(base_rgb=rgb[:,0].permute(0,3,1,2),wrist_rgb=rgb[:,1].permute(0,3,1,2),
                    state=self.states[idx],actions=self.actions[start[:,None]+offsets],
                    action_mask=self.h[None,:]<length[:,None],
                    **{k:v[word] for k,v in self.tokens.items()})
    def paired_batch(self,items):
        x,y,_=zip(*items)
        batch=self.batch(list(x)+list(y))
        for k in ('base_rgb','wrist_rgb','state'):
            batch[k]=batch[k][:len(x)].repeat((2,)+(1,)*(batch[k].ndim-1))
        return batch

