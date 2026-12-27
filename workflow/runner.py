"""V4 experiment scheduler. Only launch.sh explicitly enables GPU work."""
import fcntl,itertools,sys,os,json,time,subprocess,math,shutil,hashlib,random,threading,traceback
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from experiment import RUN,PROJECT,LOGS,read,write,digest,record,verify_evaluation,TASK_COUNTS,GIB
sys.path.insert(0,str(PROJECT))
from design_v4 import schedule,full_steps
from evaluation.evaluate_multitask import _aggregate
V3=RUN.parent/'exp3_20261216_v3'
REPORT=RUN/'reports'
DEFAULT=(1,8)
GRID=list(itertools.product([1,2,4,8,12,16],[1,2,4,8]))
MODELS={f'm{i}':V3/f'training/main/step_{i*1000}.pt' for i in [80,85,90,105]}
MODELS.update(m60=V3/'training/main/diagnostic.pt',t24=V3/'training/tune/step_24000.pt',t30=V3/'training/tune/step_30000.pt')
for family, prefix, total in [('main','m',120000),('tune','t',30000)]:
    for snapshot in (V3/'training'/family).glob('step_*.pt'):
        step=int(snapshot.stem.split('_')[1])
        if 3*step>=total:MODELS[prefix+str(step//1000)]=snapshot
ZH=['物品归位','平推罐头','左右搬运','顺序按键']
def notify(key,title,msg):
    p=RUN/'mail'/f'{key}.json'
    if not p.exists():
        from datetime import datetime,timezone
        write(p,dict(key=key,subject='实验三 V4｜'+title,body=msg,created=datetime.now(timezone.utc).isoformat()))
def guard(extra=0):
    if shutil.disk_usage(RUN).free<(5+extra)*GIB:raise OSError('5 GiB reserve')
def run(label,*args,cwd=PROJECT):
    guard()
    log=LOGS/(label+'.log')
    with log.open('a') as f:
        print(*args,file=f,flush=True)
        code=subprocess.call([sys.executable,'-Bu',*map(str,args)],cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
    if code:
        tail=log.read_text(errors='replace')[-3500:]
        if any(t in tail for t in ('No space left','No usable temporary','5 GiB reserve')):
            raise OSError(28,'No space left during '+label)
        raise RuntimeError(f'{label} failed ({code}), see {log}')
def rank(r):
    return (-round(r['mean'],10),-min(r['rates']),r['id'],r['k'],r['n'])
def desc(r):
    return f"{r['id']} K={r['k']} N={r['n']} 均值 {r['mean']:.2%}，"+'，'.join(f"{z} {v:.1%}" for z,v in zip(ZH,r['rates']))
def unique(rows):
    return list({(r['id'],r['k'],r['n']):r for r in rows}.values())
def grid_shortlist(rows):
    return unique(sorted(rows,key=rank)[:6]+sorted(rows,key=lambda r:(-r['rates'][3],rank(r)))[:2]+[r for r in rows if (r['k'],r['n'])==DEFAULT])
def config(r):return r['k'],r['n']
def jobs(depth):
    return [(i,j) for i in range(17) for j in range(min(depth,10 if i==2 else 5))]
def compare(row,ref):
    def mapping(item):
        return {(e['suite'],e['semantic_variant'],e['environment_seed']):e['success'] for e in read(Path(item['file']))['results']}
    x,y=mapping(row),mapping(ref)
    assert x.keys()==y.keys()
    return {s:dict(gain=sum(x[k] and not y[k] for k in x if k[0]==s),loss=sum(y[k] and not x[k] for k in x if k[0]==s)) for s in TASK_COUNTS}
@lru_cache(None)
def modelhash(path):return digest(path)
def evaluate(name,kn=DEFAULT,depth=10,tag='search',project=PROJECT,video=False,override=None):
    from evaluation.evaluate_multitask import _variant_list
    ck=Path(override or MODELS[name]);sha=modelhash(ck);k,n=kn
    ident=f'{name}_k{k}_n{n}'
    dest=RUN/'evaluation'/tag/ident
    dest.mkdir(parents=True,exist_ok=True)
    trace=tag=='search'
    script='evaluation/'+('diagnose_v4.py' if trace else 'evaluate_multitask.py')
    args=[script,'--checkpoint',ck,'--device','cuda','--execute-k',k,'--action-samples',n,'--output-dir',dest]
    if not video:args+=['--no-video']
    variants=_variant_list()
    def cached(job):
        i,j=job;v=variants[i]
        found=list((dest/v['suite']).glob(v['episode_prefix']+f'_seed_{j+1}_*.json'))
        if len(found)!=1:return None
        row=read(found[0]);cfg=row['evaluation_config']
        assert (row['suite'],row['semantic_variant'],row['environment_seed'],row['rollout_index'])==(v['suite'],v['semantic_variant'],j+1,j)
        assert (cfg['checkpoint_sha256'],row['execution_k'],row['action_samples'],row['device'],row['flow_steps'],row['guidance_scale'],cfg['save_video'])==(sha,k,n,'cuda',5,1.,video)
        assert not row['invalid_action'] and row['both_cameras_rendered_before_torch'] and not row['torch_loaded_before_first_render']
        if trace:assert 'trace' in row and (dest/'traces'/(found[0].stem+'.npz')).is_file()
        if video:assert found[0].with_suffix('.mp4').stat().st_size>0
        return row
    def worker(job):
        if cached(job) is None:
            i,j=job
            run(f'{tag}_{ident}_{i}_{j}',*args,'--variant-index',i,'--rollout-index',j,cwd=project)
        result=cached(job);assert result
        return result
    full=depth==10
    filename=dest/('multitask_results.json' if full else f'screen_{depth}.json')
    record('evaluate',model=name,k=k,n=n,tag=tag,depth=depth)
    for workers in [4,2,1]:
        try:
            guard(.1)
            if full and not filename.exists():
                run(f'{tag}_{ident}',*args,'--concurrency',workers,cwd=project)
            if full:
                rows=[cached(job) for job in jobs(depth)]
                assert all(rows) and len(rows)==90
                agg=verify_evaluation(dest,ck,rows[0]['checkpoint_step'])
                assert agg['results']==rows
            else:
                with ThreadPoolExecutor(workers) as pool:rows=list(pool.map(worker,jobs(depth)))
                agg=_aggregate(rows);write(filename,agg)
            break
        except RuntimeError:
            if workers==1:raise
            record('retry',workers=workers,model=name);time.sleep(10)
    rates=[agg['by_suite'][s]['success_rate'] for s in TASK_COUNTS]
    assert math.isclose(sum(rates)/4,agg['mean_task_success_rate'])
    r=dict(id=name,k=k,n=n,mean=sum(rates)/4,rates=rates,file=str(filename),sha=sha,step=rows[0]['checkpoint_step'],tag=tag,count=len(rows))
    if trace:
        ratios=[x['trace']['mean_motion_retained'] for x in rows if x['trace']['mean_motion_retained'] is not None]
        r['motion_retained']=sum(ratios)/len(ratios) if ratios else None
        r['failures']=dict(Counter(x['trace']['category'] for x in rows))
        r['button_still30']=sum(x['suite']=='button_sequence' and not x['success'] and x['trace']['longest_still']>=30 for x in rows)
    write(dest/f'score_{depth}.json',r)
    record('score',**r)
    return r
def search():
    base=evaluate('m80',tag='default_check')
    early=evaluate('m60')
    quick=[evaluate('m80',kn,1) for kn in GRID]
    mid=[evaluate('m80',config(q),3) for q in grid_shortlist(quick)]
    finalists=[evaluate('m80',config(r)) for r in sorted(mid,key=rank)[:4]]
    pairs=[(name,config(r)) for name in ['m60','m80','m85','m90','t24','t30'] for r in sorted(finalists,key=rank)[:2]]
    full=unique([base,early]+finalists)
    known={(r['id'],config(r)) for r in full}
    cross=[evaluate(name,kn,1) for name,kn in pairs if (name,kn) not in known]
    full=unique(full+[evaluate(r['id'],config(r)) for r in sorted(cross,key=rank)[:4]])
    # Give every surviving historical snapshot a common full-length comparison.
    shared=config(min(finalists,key=rank))
    known={(r['id'],config(r)) for r in full}
    for model in sorted(MODELS):
        if (model,shared) not in known:full.append(evaluate(model,shared))
    write(REPORT/'search.json',dict(quick=quick,mid=mid,cross=cross,full=full))
    notify('01-search','推理搜索完成',desc(min(full,key=rank))+'。默认复核 '+desc(base))
    return full
def diagnostic(rows):
    if not (REPORT/'offline.json').exists():
        run('offline','offline_v4.py',*(MODELS[k] for k in ['m60','m80','m105','t24','t30']))
    default=evaluate('m80')
    winner=min(rows,key=rank)
    f=default['failures']
    info=dict(default=default,best=winner,paired=compare(winner,default),
              wait_signal=bool(default['button_still30'] or f.get('no_descent') or f.get('stall')),
              drift=bool(f.get('drift') or f.get('press_insufficient') or f.get('no_lift') or f.get('push_miss')),
              earlier=next(r['mean'] for r in rows if r['id']=='m60' and config(r)==DEFAULT)>=default['mean']+.03)
    write(REPORT/'diagnosis.json',info)
    notify('02-diagnosis','失败诊断完成',desc(default)+'。诊断分类 '+str(f)+'。配对变化 '+str(info['paired']))
    return info

def extra_jobs(rows):
    # Allocate at least one episode per observed failure, using entirely new seeds.
    cases=[x for x in rows if not x['success']]
    assert cases
    rng=random.Random(20261226);rng.shuffle(cases)
    mapping={(r['suite'],r['variant']):r['i'] for r in read(PROJECT/'data/main_index.json')['rows']}
    result=[]
    for j in range(360):
        x=cases[j%len(cases)];i=mapping[x['suite'],x['semantic_variant']]
        why=x.get('trace',{}).get('category')
        if i>=5:
            phase=0 if not x['task_state']['sequence_progress'] else 2 if why in ('press_insufficient','no_descent') else 1+rng.randrange(2)
        else:phase=j%3
        result.append(dict(i=i,j=j,seed=2000000+j,phase=phase,stage='tune',split='train',audit=True))
    return result

def train(mode,best,weighted):
    out=RUN/'training'/mode
    out.mkdir(exist_ok=True,parents=True)
    total,warm,early,late=schedule(mode)
    path=out/'training_metrics.json'
    mem=Path('/sys/fs/cgroup/memory.max')
    if mem.exists() and mem.read_text().strip().isdigit() and int(mem.read_text())<45*GIB:
        raise RuntimeError('Host memory quota insufficient for frame cache, see GPU environment log')
    if mode=='C':
        data=PROJECT/'data'
        if not (data/'tune_rows.json').exists():
            guard(8)
            write(data/'tune_jobs.json',extra_jobs(read(Path(best['file']))['results']))
            run('collect_C','collect_v3.py','tune','--workers',6)
        if not (data/'tune_index.json').exists():run('audit_C','audit_v3.py','tune')
        audit=read(data/'tune_audit.json')
        assert audit['total']==audit['unique']==1860 and not audit['near_duplicate_pairs']
        assert all(r['replay_error'] is not None for r in read(data/'tune_rows.json'))
    if not path.exists() or read(path)['status']!='complete':
        guard(1)
        init=[] if mode=='D' else ['--init',MODELS[best['id'] if mode=='C' else 'm80']]
        batch=read(out/'training_config.json')['physical_batch_size'] if (out/'training_config.json').exists() else 64
        while True:
            try:
                run('train_'+mode,'train_v4.py',mode,'--batch',batch,'--output',out,*init,*(['--weighted'] if weighted else []))
                break
            except RuntimeError:
                if batch==16 or 'out of memory' not in (LOGS/f'train_{mode}.log').read_text()[-2500:].lower():raise
                batch//=2
    m=read(path)
    assert m['status']=='complete' and m['last_step']==total
    with (out/'steps.jsonl').open() as f:
        for j,line in enumerate(f,1):
            x=json.loads(line);assert x['step']==j and math.isfinite(x['loss']) and math.isfinite(x['gradient_norm'])
    assert j==total
    notify('03-train-'+mode,f'实验 {mode} 训练完成',f"训练 {total} 步，最低验证损失 {m['best_validation_loss']:.6f}，第 {m['best_step']} 步。")
    def label(i):return f'{mode}-{i}'
    saved=sorted(int(p.stem.split('_')[1]) for p in out.glob('step_*.pt'))
    assert set(early+late)<=set(saved)
    required=full_steps(total,saved,m['best_step'])
    for i in set(early+required):
        p=out/f'step_{i}.pt'
        MODELS[label(i)]=p if i in saved else out/'best_checkpoint.pt'
        assert MODELS[label(i)].exists()
    kn=config(best)
    quick=[evaluate(label(i),kn,1) for i in early]
    chosen={r['id'] for r in sorted(quick,key=rank)[:2]}|{label(i) for i in required}
    rows=[evaluate(k,kn) for k in sorted(chosen)]
    assert set(required)<={r['step'] for r in rows if r['count']==90}
    write(REPORT/f'{mode}_coverage.json',dict(total=total,saved=saved,required=required,completed=[r['step'] for r in rows]))
    top=min(rows,key=rank)
    default=evaluate(top['id'],DEFAULT)
    rows=unique(rows+[default])
    write(REPORT/f'{mode}.json',dict(quick=quick,full=rows,paired=compare(min(rows,key=rank),best)))
    notify('04-eval-'+mode,f'实验 {mode} 评测完成',desc(min(rows,key=rank))+'。默认配置 '+desc(default))
    return rows

def stable(r):
    if r['mean']<.90:return False
    trials=[evaluate(r['id'],config(r),tag='repeat'+str(i)) for i in [1,2]]
    write(REPORT/f"repeat_{r['id']}_{r['k']}_{r['n']}.json",trials)
    return all(x['mean']>=.90 for x in trials)

def main():
    assert os.environ.get('V4_GPU_CONFIRMED')=='yes'
    guard(1)
    if (REPORT/'finished.json').exists():
        finish=read(REPORT/'finished.json')
        notify('07-submission','复测和整理完成',finish['message'])
        return
    assert digest(PROJECT/'checkpoints/minivla_base.pt')==read(V3/'training/main/training_config.json')['source_sha256']
    assert digest(MODELS['m80'])==read(V3/'selection.json')['sha256']
    run('preflight','-c','from benchmark.generate_pilot_demonstrations import frozen_hash_audit; assert frozen_hash_audit()["all_match"]')
    run('environment','-c','import torch,shutil;print(torch.cuda.get_device_properties(0),shutil.disk_usage("."))')
    run('gpu','training/probe_cuda.py','--checkpoint',MODELS['m80'])
    run('strict_load','-c','from training.model_setup import *;m,_,_,p=load_pretrained_model(device="cuda",action_horizon=16);assert all(torch.equal(v.cpu(),p["model_state_dict"][k]) for k,v in m.state_dict().items())')
    notify('01-start','GPU 测试启动','已通过基座哈希、冻结文件和 CUDA 探针检查。')
    rows=search();info=diagnostic(rows)
    # Preserve the archived V3 result as a floor, independent of repeat noise.
    archived=read(V3/'selection.json')
    baseline=dict(id='m80',k=1,n=8,mean=archived['mean'],rates=[archived['by_suite'][s]['success_rate'] for s in TASK_COUNTS],
                  tag='archive',step=80000,file=archived['evaluation'],sha=archived['sha256'],count=90)
    rows.append(baseline)
    best=min(rows,key=rank);stale=0;weighted=False
    modes=list('AB' if info['wait_signal'] else 'BA')
    # Branches C and D require independent evidence even if both initial trials stall.
    if info['drift']:modes.append('C')
    offline=read(REPORT/'offline.json')
    def err(key):
        values=offline[str(MODELS[key])].values()
        return sum(x['mae_first']*x['n'] for x in values)/sum(x['n'] for x in values)
    if info['earlier'] or err('m80')>1.2*err('m60'):modes.append('D')
    write(REPORT/'branches.json',dict(modes=modes,mae60=err('m60'),mae80=err('m80')))
    stop='完成适用的对照实验'
    for mode in modes+[None]:
        write(REPORT/'scores.json',rows)
        if stable(best):
            stop='连续两次独立复测均达 90%'
            notify('05-target','稳定达标',desc(best));break
        if mode is None:break
        previous=best
        results=train(mode,previous,weighted and mode=='D')
        rows.extend(results);best=min(rows,key=rank)
        if mode=='A':weighted=best['id'].startswith('A-')
        if best['mean']>previous['mean']+1e-10:notify('05-best-'+mode,'刷新最佳',desc(best))
        stale=stale+1 if best['mean']-previous['mean']<.01-1e-10 else 0
        if stale>=2 and mode==modes[-1]:stop='连续两轮增益不足 1 个百分点且无剩余证据支持的新实验'
    default=evaluate(best['id'],DEFAULT,tag='final_default')
    video=evaluate(best['id'],config(best),tag='video',video=True)
    assert len(list(Path(video['file']).parent.rglob('*.mp4')))==90
    write(REPORT/'selection.json',dict(best=best,default=default,video=video,reason=stop))
    from delivery import deliver
    message=deliver(rows,best,default,video,stop,MODELS[best['id']],evaluate,desc)
    write(REPORT/'finished.json',dict(message=message))
    notify('07-submission','复测和整理完成',message)
if __name__=='__main__':
    if os.environ.get('V4_GPU_CONFIRMED')!='yes':raise SystemExit('GPU confirmation missing')
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as e:
            record('error',reason=str(e),trace=traceback.format_exc())
            notify('alert-'+str(int(time.time())),'运行异常',str(e)[:450]);raise
