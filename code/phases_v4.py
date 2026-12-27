"""Labels refer to the supplied expert schedule, not to policy input."""
import numpy as np
def runs(mask):
    d=np.diff(np.r_[0,mask,0])
    return zip(np.flatnonzero(d==1),np.flatnonzero(d==-1))
def labels(a,i):
    t=np.arange(len(a))
    if i>=5:
        return np.select([t<28,t<66,t<84,t<104,t<121,t<132],
            ['approach','press1','lift','wait','transfer','above2'],'press2')
    if i==2:
        return np.select([t<len(t)*.25,t<len(t)*.8],['push_early','push_mid'],'push_late')
    change=np.flatnonzero(np.diff(a[:,6]))+1
    if not len(change):return np.full(len(t),'unresolved')
    c=change[0];r=change[-1] if len(change)>1 else len(a)
    return np.select([t<c-8,t<c+58,t<c+105,t<r-65,t<r,t<r+10],
        ['approach','grasp','lift','transport','descent','release'],'retreat')
def weights(a,i):
    w=np.ones(len(a))
    if i<5:return w
    # Protect first press/contact and all gripper changes. No deletion or time splicing.
    for start,end in runs(np.linalg.norm(a[:,:3],axis=1)<1e-6):
        if end-start<5 or start<75 or end>=len(a):continue
        w[start+1:end-2]=.2
        w[end-2:end+4]=3.
    for t in np.flatnonzero(np.diff(a[:,6]))+1:w[max(0,t-8):t+9]=1
    return w
