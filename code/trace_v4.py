"""Diagnostics only. Read the simulator after each step, never feed task state to policy."""
from pathlib import Path
import numpy as np
from itertools import groupby

class Trace:
    def __init__(self,task,variant):
        self.variant=variant
        self.rows=[];self.plans=[];self.draws=[]
        self.ref=None
        if variant>=5:
            path=Path(__file__).parent/'data/references'/f'{variant}.npy'
            if path.is_file():self.ref=np.load(path)
    def add(self,task,action,chunk,index,samples,obs):
        if index==0:
            self.plans.append(chunk.copy())
            self.draws.append(samples.detach().cpu().numpy())
        t=task._task_state()
        x=task.environment.scene.eef_pose()[0]
        target=task.environment.controller.target_position
        if self.variant>=5:
            k=t['expected_sequence'][1]
            goal=t['panel']['positions_xy'][k]
            meta=[t['sequence_progress'],t['depressions_m'][k],*goal]
        else:
            if 'objects' in t:obj=t['objects'][t['requested_object']]
            else:obj=t['tomato_soup_can']
            goal=t['target_center_xy'] if 'target_center_xy' in t else t['target_centers_xy'][t['requested_side']]
            meta=[*obj['position'],*goal,t['stable_step_count']]
        self.rows.append([*action,*x,*target,*obs['state'],*meta])
    def save(self,dest,success,reason):
        x=np.asarray(self.rows,dtype='f4')
        if not len(x):raise ValueError('empty trace')
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,steps=x,plans=np.array(self.plans),action_draws=np.array(self.draws))
        tmp.replace(dest)
        p=x[:,7:10];a=x[:,:7];m=x[:,22:]
        still=np.linalg.norm(np.diff(p,axis=0),axis=1)<.0002
        longest=max((sum(1 for _ in seq) for k,seq in groupby(still) if k),default=0)
        d=dict(longest_still=longest,controller_gap_mm=float(np.max(np.linalg.norm(x[:,10:13]-p,axis=1))*1000))
        draws=np.asarray(self.draws)[:,:,0,:3]
        den=np.linalg.norm(draws,axis=2).mean(axis=1)
        moving=den>1e-5
        kept=np.linalg.norm(draws.mean(axis=1),axis=1)
        d['mean_motion_retained']=float((kept[moving]/den[moving]).mean()) if moving.any() else None
        d['mean_draw_disagreement']=float(draws.std(axis=1).mean())
        failure='success' if success else 'timeout'
        if self.variant>=5:
            dist=np.linalg.norm(p[:,:2]-m[:,2:4],axis=1)
            post=m[:,0]>=1;above=post&(dist<.022)
            d.update(first_correct=bool(post.any()),closest_second_mm=float(dist[post].min()*1000) if post.any() else None,
                     second_max_mm=float(m[:,1].max()*1000),lowest_z_above=float(p[above,2].min()) if above.any() else None)
            if self.ref is not None:
                # Minimum distance to the whole spatial path, independent of timing.
                delta=np.min(np.linalg.norm(p[:,None]-self.ref[None,:],axis=2),axis=1)
                hit=np.flatnonzero(delta>.025)
                d.update(first_off_path=int(hit[0])+1 if len(hit) else None,max_off_path_mm=float(delta.max()*1000))
            if not success:
                if not post.any():failure='first_failed'
                elif (reason or '').startswith('wrong_button'):failure='wrong_second'
                elif above.any():failure='no_descent' if d['lowest_z_above']>.98 else 'press_insufficient'
                elif d.get('max_off_path_mm',0)>25:failure='drift'
                elif longest>=30:failure='stall'
        else:
            obj=m[:,:3];goal=m[:,3:5]
            distance=np.linalg.norm(p[:,:2]-obj[:,:2],axis=1)
            close=np.flatnonzero(a[:,6]>0);opens=np.flatnonzero(np.diff(a[:,6])<0)
            d.update(first_close=int(close[0])+1 if len(close) else None,open_steps=(opens+2).tolist(),
                grasp_xy_mm=float(distance[close[0]]*1000) if len(close) else None,
                lift_mm=float((obj[:,2].max()-obj[0,2])*1000),travel_mm=float(np.linalg.norm(obj[-1,:2]-obj[0,:2])*1000),
                final_error_mm=float(np.linalg.norm(goal[-1]-obj[-1,:2])*1000),stable_steps=int(m[-1,-1]))
            if not success:
                if self.variant==2:failure='push_no_motion' if d['travel_mm']<5 else 'push_miss'
                else:failure='no_close' if not len(close) else 'no_lift' if d['lift_mm']<20 else 'place_failed'
        d['category']=failure
        return d
