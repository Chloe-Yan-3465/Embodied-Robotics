import random
import numpy as np
QUOTAS=(10,10,8,6,6)+12*(2,)
class Sampler:
    weighted=False
    new_count=32
    def sample(self,step,tune=False):
        # Stateless step-indexed sampler. Replaying an optimizer step reproduces its exact batch.
        rng=random.Random(711112+step+int(tune)*1000000)
        def choose(items):
            if self.weighted:
                return rng.choices(items,weights=self.importance[items],k=1)[0]
            return rng.choice(items)
        def pick(group):
            normal,critical,correction=group
            if len(correction) and rng.random()<.35:return choose(correction)
            return choose(critical if len(critical) and rng.random()<.45 else normal)
        batch=[]
        for _ in range(5):
            pair=rng.choice(self.paired);idx=rng.choice(range(0,26))
            batch.extend([g[0][idx] for g in (pair[0],pair[1])])
        for i,n in enumerate(QUOTAS[:5]):
            batch.extend(pick(rng.choice(self.groups[i])) for _ in range(n-(5 if i<2 else 0)))
        for i in range(5,17):
            # Shared observations contrast the two decision points across instructions.
            t=choose(np.array([0,0,12,24,30] if step%2 else [95,100,103,104])+self.canonical[i])-self.canonical[i]
            batch.extend([self.canonical[i]+t,pick(rng.choice(self.groups[i]))])
        assert len(batch)==64
        if tune:
            batch=rng.sample(batch,64-self.new_count)+[pick(rng.choice(self.extra)) for _ in range(self.new_count)]
        rng.shuffle(batch)
        return np.asarray(batch,dtype='int64')
