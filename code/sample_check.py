from sampling_v4 import Sampler,QUOTAS
from index_v3 import *
from phases_v4 import labels,weights
from collections import Counter
def run():
    bank=Sampler();bank.groups=defaultdict(list);bank.canonical={};pairs=defaultdict(dict)
    w=[];ph=[];tasks=[];pos=0
    for r in read(DATA/'main_index.json')['rows']:
        if r['split']!='train':continue
        with h5py.File(path_for(r)) as h:a=h['episodes'][r['id']]['action'][:]
        n=len(a);i=r['i'];l=labels(a,i)
        good=np.flatnonzero(valid_lengths(n,r['exclude'])>0)
        if i>=5:
            crit=np.r_[0:36,90:124]
            if r['file']=='original':bank.canonical[i]=pos
        else:
            switches=np.flatnonzero(np.diff(a[:,6]))+1
            crit=np.array([j for t in switches for j in range(t-16,t+10)],int)
        corr=[j for t in r['exclude'] for j in range(t+1,t+13)]
        group=(good+pos,np.intersect1d(crit,good)+pos,np.intersect1d(np.array(corr,int),good)+pos)
        bank.groups[i].append(group)
        if i<2 and r['file']!='original':pairs[r['seed']][i]=group
        ph.extend([('masked' if j in r['exclude'] else str(l[j])) for j in range(n)])
        w.extend(weights(a,i));tasks.extend([i]*n);pos+=n
    bank.paired=list(pairs.values());bank.importance=np.asarray(w);tasks=np.array(tasks);report={}
    for bank.weighted in [False,True]:
        c=Counter()
        for step in range(1,2001):
            x=bank.sample(step)
            assert np.array_equal(np.bincount(tasks[x]),QUOTAS)
            c.update(ph[j] for j in x)
        assert not c['masked']
        report['A' if bank.weighted else 'V3']=dict(c)
    print(report);write(ROOT.parent/'reports/sampling.json',report)
if __name__=='__main__':run()
