"""Success-only corrective demonstrations, isolated from evaluation and the frozen expert."""
import os, sys, json, hashlib, math, shutil, time, argparse
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py
from benchmark.generate_pilot_demonstrations import (
    RecordingTaskProxy, run_accepted_expert, pilot_plans, build_task, frozen_hash_audit)
from benchmark.demonstration_recorder import DemonstrationRecorder, write_episode_group
from benchmark.core.cartesian_delta_controller import POSITION_SCALE_METRES

P = Path(__file__).resolve().parent
DATA = P/'data'
OLD = Path(os.environ.get('EXP3_SOURCE_DATA',P.parent.parent/'exp3_20261215/project/data')).resolve()
PLANS = pilot_plans()
GIB = 2**30
def save(path, x):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(path)
def read(path):
    return json.loads(Path(path).read_text())
def capacity(extra=0):
    if shutil.disk_usage(DATA).free < 5*GIB+extra:
        raise RuntimeError('Not enough disk to preserve 5 GiB reserve')
def main_jobs():
    jobs=[]
    for i,n in enumerate([240,240,120,120,120]+[29]*12):
        for j in range(n):
            seed=10000+1000*(0 if i==1 else i)+j
            split='train' if j<([200,200,100,100,100]+[24]*12)[i] else 'validation'
            jobs.append(dict(i=i,j=j,seed=seed,split=split,stage='main'))
    return jobs
def correction(job,attempt):
    i,j=job['i'],job['j']
    tune=job['stage']=='tune'
    if i<5 and not tune: return None
    # Shared design across instructions, held-out indices have independent offsets.
    rng=np.random.default_rng(820100+100*j+attempt+(100000 if tune else 0))
    if i>=5:
        phase=job.get('phase',j%3)
        lo,hi=([(4,23),(81,114),(118,145)] if tune else [(4,23),(81,103),(107,127)])[phase]
        mm=rng.uniform(2,8)
    else:
        phase=job.get('phase',0)
        lo,hi=([(15,38),(60,85),(145,195)] if i!=2 else [(20,50),(70,110),(125,185)])[phase]
        mm=rng.uniform(1,3)
    a=rng.uniform(0,2*math.pi)
    return dict(index=int(rng.integers(lo,hi)),phase=phase,
                xy_mm=[mm*math.cos(a),mm*math.sin(a)])
class Recorder(RecordingTaskProxy):
    def __init__(self,t,r,perturb,audit):
        super().__init__(t,r,audit_live_alignment=audit)
        self.offset=perturb
        self.positions=[]
        self.excluded=[]
    def step(self,action):
        idx=self._task.step_count
        if self.offset and idx==self.offset['index']:
            action=np.array(action,dtype=np.float64,copy=True)
            action[:2]+=np.array(self.offset['xy_mm'])/(1000*POSITION_SCALE_METRES)
            self.excluded.append(idx)
        result=super().step(action)
        self.positions.append(self.environment.scene.eef_pose()[0].copy())
        return result

def check_replay(t,p,seed,episode):
    obs=t.reset(seed=seed,variant=p.variant,perturbed=p.perturbed)
    maxima=[0.,0.,0.]
    for k in range(len(episode.action)+1):
        for ix,name in enumerate(('base_rgb','wrist_rgb','state')):
            a=obs[name].astype(np.float64 if ix==2 else np.int16)
            maxima[ix]=max(maxima[ix],float(np.abs(a-getattr(episode,name)[k]).max()))
        if k<len(episode.action):
            obs,_=t.step(episode.action[k])
    assert t.logical_status=='success' and max(maxima[:2])<=1 and maxima[2]<=1e-6,maxima
    return maxima

def run_job(job):
    i=job['i']; p=PLANS[i]; audit=job.get('audit',False)
    seed=job['seed']; name=p.episode_id(seed)
    path=DATA/job['stage']/(name+'.h5')
    if path.exists():
        with h5py.File(path,'r') as f:
            entry=json.loads(f.attrs['row'])
            assert entry['job']==job and name in f['episodes']
            return entry
    capacity(256*2**20)
    t=build_task(p)
    try:
        for attempt in range(10):
            if i<5 and attempt:
                # If either object fails, reject the entire pair and try a new shared layout.
                if job['stage']=='main' and i in (0,1):return dict(reject=True,job=job)
                seed=job['seed']+attempt*1000000
                name=p.episode_id(seed); path=DATA/job['stage']/(name+'.h5')
            offset=correction(job,attempt)
            obs=t.reset(seed=seed,variant=p.variant,perturbed=p.perturbed)
            from OpenGL import GL
            renderer=GL.glGetString(GL.GL_RENDERER).decode()
            assert 'NVIDIA' in renderer,renderer
            r=DemonstrationRecorder()
            r.begin_episode(obs,dict(episode_id=name,task_name=p.task_name,suite=p.suite,
                semantic_variant=p.semantic_variant,variant=p.variant,language=p.instruction(),
                seed=seed,perturbed=p.perturbed,policy_hz=20,max_steps=600))
            proxy=Recorder(t,r,offset,audit)
            result=run_accepted_expert(p,proxy)
            if result['logical_status']!='success':continue
            if offset and not proxy.excluded:continue
            ep=r.finalize_episode(success=True,success_step=result['success_step'],success_reason=result['success_reason'])
            assert proxy.maximum_controller_requested_action_difference<1e-6
            assert proxy.maximum_controller_clipped_action_difference<1e-6
            assert proxy.maximum_preexecution_clip_delta<1e-6
            trace=np.array(proxy.positions,dtype='f4')
            delta=None
            if offset and i>=5:
                ref=np.load(DATA/'references'/f'{i}.npy')
                k=offset['index'];end=min(len(trace),len(ref),k+18)
                delta=float(np.linalg.norm(trace[k:end]-ref[k:end],axis=1).max()*1000)
                if delta<0.7:continue
            err=check_replay(t,p,seed,ep) if audit else None
            row=dict(id=name,seed=seed,i=i,job=job,suite=p.suite,variant=p.semantic_variant,
                split=job['split'],file=str(path.relative_to(DATA)),offset=offset,
                exclude=proxy.excluded,steps=len(ep.action),delta_mm=delta,replay_error=err,
                renderer=renderer,attempt=attempt)
            tmp=path.with_suffix('.pending')
            with h5py.File(tmp,'w') as f:
                g=write_episode_group(f.create_group('episodes'),ep)
                g.create_dataset('eef',data=trace)
                f.attrs['row']=json.dumps(row)
            tmp.replace(path)
            return row
        raise RuntimeError(f'No valid recovery for {job}')
    finally:t.close()

def reference(i):
    p=PLANS[i]
    with h5py.File(OLD/'multitask_demonstrations.hdf5','r') as f:
        k=p.episode_id(1000+100*i)
        a=f['episodes'][k]['action'][:]
    t=build_task(p)
    try:
        t.reset(seed=1000+100*i,variant=p.variant,perturbed=False)
        ref=[]
        for x in a:
            t.step(x)
            ref.append(t.environment.scene.eef_pose()[0].copy())
        assert t.logical_status=='success'
        np.save(DATA/'references'/f'{i}.npy',ref)
    finally:t.close()

def run_group(jobs):
    for trial in range(12):
        out=[run_job(j) for j in jobs]
        if not any('reject' in x for x in out):return out
        jobs=[dict(j,seed=j['seed']+40000) for j in jobs]
    raise RuntimeError('Unrecoverable expert failure in paired layouts')

def collect(jobs,workers):
    groups=defaultdict(list)
    for j in jobs: groups[j['seed']].append(j)
    start=time.time();rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for group in pool.map(run_group,groups.values(),chunksize=1,buffersize=workers*2) if sys.version_info>=(3,14) else pool.map(run_group,groups.values(),chunksize=1):
            for x in group:
                rows.append(x)
                print(f"{len(rows)}/{len(jobs)} {x['id']} {x['steps']} steps delta_mm={x['delta_mm']} elapsed={time.time()-start:.1f}",flush=True)
            if len(rows)%20==0:capacity(128*2**20)
    return rows

def pilot(workers):
    (DATA/'references').mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:list(pool.map(reference,range(5,17)))
    jobs=[dict(j,audit=True) for j in main_jobs() if (j['i']>=5 and j['j'] in (0,1,2,24)) or (j['i']<5 and j['j']==0)]
    rows=collect(jobs,workers)
    assert len(rows)==53 and all(r['replay_error'] is not None for r in rows)
    print('PILOT PASS',Counter(r['suite'] for r in rows),flush=True)
    save(DATA/'pilot.json',rows)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['pilot','main','tune'])
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    assert frozen_hash_audit()['all_match']
    (DATA/'main').mkdir(exist_ok=True)
    if args.mode=='pilot':pilot(args.workers)
    else:
        pre=read(DATA/'pilot.json')
        done={(j['job']['i'],j['job']['j']) for j in pre}
        jobs=[dict(j,audit=True) if (j['i'],j['j']) in done else j for j in main_jobs()]
        if args.mode=='tune':
            (DATA/'tune').mkdir(exist_ok=True)
            jobs=read(DATA/'tune_jobs.json')
        rows=collect(jobs,args.workers)
        assert frozen_hash_audit()['all_match']
        save(DATA/(args.mode+'_rows.json'),rows)
    assert frozen_hash_audit()['all_match']
if __name__=='__main__':main()
