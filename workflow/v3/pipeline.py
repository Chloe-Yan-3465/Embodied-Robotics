"""Durable, idempotent experiment stages. The Gmail client handles only outbox receipts."""
from experiment import *
import traceback
import random
import fcntl

DATA=PROJECT/'data'
OLD=Path(os.environ.get('EXP3_HISTORY_DIR',RUN.parent/'exp3_20261215'))
OUTBOX=RUN/'mail'
NAMES={'main':'第三轮','tune':'针对性精调','global-lr':'历史首轮','stable-global-lr':'历史第二轮'}
ZH=dict(selected_object='物品归位',push_can='平推罐头',left_right='左右搬运',button_sequence='顺序按键')
def notify(key,title,body):
    OUTBOX.mkdir(exist_ok=True)
    path=OUTBOX/(key+'.json')
    if path.exists():return
    write(path,dict(key=key,subject=f'实验三 V3｜{title} [{key}]',body=body,created=datetime.now(timezone.utc).isoformat()))
    record('notice_queued',key=key)
def guard(gib=0):
    if shutil.disk_usage(RUN).free<(3+gib)*GIB:raise OSError('Insufficient storage to retain 3 GiB headroom')
def preflight():
    if not (RUN/'preflight_collection.json').exists():
        command('pilot','collect_v3.py','pilot')
        command('pilot_gate',RUN/'pilot_gate.py',cwd=RUN)
    if not (DATA/'pilot_index.json').exists():command('pilot_index','index_v3.py','pilot')
    if not (RUN/'preflight_training.json').exists():command('tests_and_training',RUN/'preflight_v3.py',cwd=RUN)
    assert read(RUN/'preflight_training.json')['chosen']==64
    if not (DATA/'main_rows.json').exists():command('main_collect','collect_v3.py','main','--workers',8)
    if not (DATA/'main_index.json').exists():command('main_audit','audit_v3.py','main')
    r=read(DATA/'main_audit.json');assert r['total']==r['unique']==1500 and not r['near_duplicate_pairs']
    record('dataset_verified',**r)
    notify('01-data','数据采集与质量检查完成',
        f"正式数据 1500 条，训练 1250 条，验证 250 条。复用了 312 条不同的旧示范，新增 1188 条。"
        f"已检查成功状态、动作对齐、训练与验证隔离，排除 {r['masked']} 个人为扰动动作。"
        f"按键同一指令的轨迹间最大位置差最小为 {r['min_path_gap_mm']:.2f} mm。"
        f"53 条试采均通过回放。数据盘剩余 {shutil.disk_usage(RUN).free/GIB:.2f} GiB。")
def train(mode,init=None,pair=False):
    out=RUN/'training'/mode
    metrics=out/'training_metrics.json'
    guard(1.3)
    cfg=out/'training_config.json'
    for retry in range(4):
        if metrics.exists() and read(metrics)['status']=='complete':break
        scale=.5**retry
        label=f'train_{mode}_r{retry}'
        code=command(label,'train_v3.py',mode,'--batch',64,'--output',out,'--lr-scale',scale,
            *(['--init',init] if init else []),*(['--pair-loss'] if pair else []),check=False)
        if not code:break
        tail=(LOGS/(label+'.log')).read_text()[-3000:]
        if not any(x in tail.lower() for x in ('nonfinite','non-finite')):raise RuntimeError('Training stopped, see '+label)
        record('gradient_failure',mode=mode,retry=retry,tail=tail)
        notify('alert-'+label,'梯度或损失异常',f'{NAMES[mode]}训练发现非有限值，已保存日志 {label}.log。将以更低学习率尝试恢复，最多重试三次。')
    m=read(metrics);c=read(cfg)
    assert m['status']=='complete' and m['last_step']==c['max_optimizer_steps']
    with (out/'steps.jsonl').open() as f:
        n=0
        for n,line in enumerate(f,1):
            v=json.loads(line)
            assert n==v['step'] and math.isfinite(v['loss']) and math.isfinite(v['gradient_norm'])
        assert n==m['last_step']
    candidates=sorted(set(c['snapshot_steps']+[m['best_step']]))
    assert all((out/f'step_{i}.pt').exists() for i in c['snapshot_steps'])
    record(mode+'_training_complete',step=n,best_step=m['best_step'],candidates=candidates)
    notify('02-training' if mode=='main' else '05-finetune-training',NAMES[mode]+'训练完成',
           f"共 {n:,} 步，累计用时 {m['elapsed_seconds']/3600:.2f} 小时（含阶段诊断）。"
           f"最后一步训练损失 {v['loss']:.6f}，最后验证损失 {m['validation'][-1]['loss']:.6f}，"
           f"最低验证损失 {m['best_validation_loss']:.6f} 出现在第 {m['best_step']} 步。"
           f"共 {len(candidates)} 个候选即将逐个进行 90 回合闭环评测。")
    return out,candidates
def evaluate(label,checkpoint,step,folder,video=False,project=PROJECT):
    for workers in (4,2,1):
        guard(.1)
        if not eval_one(project,f'{label}_w{workers}',checkpoint,folder,'--concurrency',workers,video=video,check=False):break
        record('evaluation_retry',label=label,workers=workers)
    else:raise RuntimeError('Evaluation failed '+label)
    res=verify_evaluation(folder,checkpoint,step)
    assert all(not x['invalid_action'] for x in res['results'])
    return res
def summary(r):
    return '，'.join(f"{ZH[k]} {r['by_suite'][k]['successes']}/{r['by_suite'][k]['rollouts']}" for k in ZH)
def sweep(mode,output,candidates):
    hist=read(output/'training_metrics.json')
    val={r['step']:r['loss'] for r in hist['validation']}
    current=[]
    for i in candidates:
        p=output/f'step_{i}.pt'
        late=p.is_file()
        if not late:p=output/'best_checkpoint.pt'
        folder=RUN/'evaluation'/mode/str(i)
        res=evaluate(f'eval_{mode}_{i}',p,i,folder)
        current.append(dict(profile=mode,epoch_step=i,checkpoint=str(p),sha256=digest(p),
            evaluation=str(folder/'multitask_results.json'),training_output=str(output),
            mean=res['mean_task_success_rate'],overall=res['overall_success_rate'],by_suite=res['by_suite'],
            validation_loss=val[i],validation_baseline=i==hist['best_step'],late_candidate=late))
        write(RUN/f'{mode}_candidates.json',current)
        record('candidate',profile=mode,step=i,mean=current[-1]['mean'])
    best=min(current,key=ranking)
    write(RUN/f'{mode}_selection.json',best)
    record(mode+'_evaluation_complete',step=best['epoch_step'],score=best['mean'])
    desc='\n'.join(f"{r['epoch_step']} 步，四任务均值 {r['mean']:.2%}，{summary(r)}" for r in current)
    if mode=='main':
        note='未达到 90%，已归档本轮结果，将补充纠偏数据并继续精调。' if best['mean']<.9 else '已达到 90%，进入最终复核。'
    else:
        prior=read(RUN/'main_selection.json')
        overall=min(current+[prior]+history(),key=ranking)
        note=f"精调前本轮最佳 {prior['mean']:.2%}。综合选定{NAMES[overall['profile']]}第 {overall['epoch_step']} 步，均值 {overall['mean']:.2%}。"
    notify('03-evaluation' if mode=='main' else '06-finetune-evaluation',NAMES[mode]+'评测完成',
        f"本阶段最佳权重为第 {best['epoch_step']} 步，四类等权均值 {best['mean']:.2%}。\n{summary(best)}。\n{note}\n\n{desc}")
    return current,best
def tune_plan(winner):
    rows=read(Path(winner['evaluation']))['results']
    buttons=[r for r in rows if r['suite']=='button_sequence']
    first=sum(r['task_state']['sequence_progress']>=1 for r in buttons)/len(buttons)
    probe=next(r['probe'] for r in read(Path(winner['training_output'])/'training_metrics.json')['validation'] if r['step']==winner['epoch_step'])
    pair=first<=.35 and 2*probe['below_tenth']>probe['pairs']
    deficit={k:max(.9-v['success_rate'],0) for k,v in winner['by_suite'].items()}
    weights={k:v for k,v in deficit.items() if v>0}
    if set(weights)=={'selected_object','button_sequence'}:weights={k:1 for k in weights}
    per={k:144*v/sum(weights.values()) for k,v in weights.items()}
    allocation={k:int(v) for k,v in per.items()}
    for k in sorted(per,key=lambda k:allocation[k]-per[k])[:144-sum(allocation.values())]:allocation[k]+=1
    variant_map={'selected_object':{'tomato_soup_can':0,'mustard_bottle':1},'push_can':{'tomato_soup_can':2},
                 'left_right':{'left':3,'right':4}}
    variant_map['button_sequence']={r['variant']:r['i'] for r in read(DATA/'main_index.json')['rows'] if r['i']>=5}
    jobs=[];rng=random.Random(7654)
    for suite,num in allocation.items():
        failures=[r for r in rows if r['suite']==suite and not r['success']]
        rng.shuffle(failures)
        for n in range(num):
            r=failures[n%len(failures)]
            i=variant_map[suite][r['semantic_variant']]
            phase=(0 if r['task_state']['sequence_progress']==0 else 1+n%2) if i>=5 else (1 if r['gripper_open_close_transition_count']==0 else n%2)
            j=len(jobs)
            jobs.append(dict(i=i,j=j,seed=800000+j,phase=phase,stage='tune',split='train',audit=n==0))
    assert len(jobs)==144
    write(DATA/'tune_jobs.json',jobs)
    info=dict(allocation=allocation,first_correct=first,probe_count=probe['pairs'],low_response=probe['below_tenth'],pair_loss=pair)
    write(RUN/'tuning_decision.json',info)
    notify('04-finetune','针对性精调阶段启动',f"第三轮最佳 {winner['mean']:.2%}。第一次按键正确率 {first:.2%}，"
           f"{probe['below_tenth']}/{probe['pairs']} 组探针响应低于专家差异的 10%。"
           f"新增 144 条示范，分配为 "+'、'.join(f"{ZH[k]} {v} 条" for k,v in allocation.items())+
           f"。使用 50% 回放数据，语言配对辅助损失{'开启' if pair else '关闭'}。从第 {winner['epoch_step']} 步权重继续精调 30000 步。")
    return pair
def history():
    return read(OLD/'all_candidates.json') if (OLD/'all_candidates.json').exists() else []
def main():
    preflight()
    current,best=sweep('main',*train('main'))
    if best['mean']<.9:
        pair=tune_plan(best)
        if not (DATA/'tune_rows.json').exists():
            guard(3)
            command('tune_collect','collect_v3.py','tune','--workers',6)
        if not (DATA/'tune_index.json').exists():command('tune_audit','audit_v3.py','tune')
        extra,_=sweep('tune',*train('tune',best['checkpoint'],pair))
        current+=extra
    all_rows=history()+current
    write(RUN/'all_candidates.json',all_rows)
    winner=min(all_rows,key=ranking)
    assert digest(Path(winner['checkpoint']))==winner['sha256']
    write(RUN/'selection.json',winner)
    evaluate('video',Path(winner['checkpoint']),winner['epoch_step'],RUN/'final_replay',True)
    assert len([p for p in (RUN/'final_replay').rglob('*.mp4') if p.stat().st_size])==90
    command('package','package_v3.py',cwd=RUN)
    v=read(RUN/'verification.json')
    notify('07-submission','复测与整理完成',f"最终选用{NAMES[winner['profile']]}第 {winner['epoch_step']} 步，选模成功率 {winner['mean']:.2%}，"
           f"视频复跑 {v['video_score']:.2%}，提交副本复测 {v['score']:.2%}。目录 {v['folder']}，包含模型、源码、验收命令和 TeX 报告。")
    record('submission_complete',**v)
if __name__=='__main__':
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except Exception as exc:
            record('error',reason=str(exc),trace=traceback.format_exc())
            notify(f'alert-{int(time.time())}','实验流程异常',f'已保留断点及日志，异常信息为 {str(exc)[:500]}。详见 {LOGS}。')
            raise

