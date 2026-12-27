"""Reproducible H=16 training and rolling recovery for the unified Mini-VLA."""
import argparse, hashlib, json, math, os, random, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from index_v3 import DATA, ROOT, read, write
from windows_v3 import FrameBank
from minivla.flow_matching import sample_flow_matching_path
from minivla.normalization import NormalizationStats
from training.model_setup import load_pretrained_model, BASE_CHECKPOINT

RUN=ROOT.parent
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(obj,path):
    if shutil.disk_usage(path.parent).free < 3*2**30+620000000:raise OSError('3 GiB disk reserve')
    tmp=path.with_suffix('.pending')
    torch.save(obj,tmp)
    tmp.replace(path)
def forward(model,batch,x,t):
    return model(**{k:batch[k] for k in ('base_rgb','wrist_rgb','state','input_ids','attention_mask','action_mask')},
                 noisy_actions=x,flow_time=t)
def contrast(model,bank,pairs,generator=None):
    b=bank.paired_batch(pairs)
    n=len(pairs)
    noise=torch.randn(n,16,7,device='cuda',generator=generator).repeat(2,1,1)
    pred=forward(model,b,noise,torch.zeros(n*2,device='cuda'))
    def gap(x):return (x[:n,:,:3]-x[n:,:,:3]).flatten(1)
    return gap(pred),gap(b['actions'])

@torch.no_grad()
def validate(model,bank,batch_size,step):
    model.eval()
    g=torch.Generator(device='cuda').manual_seed(421310)
    errors=[];den=[];gripper=[]
    for i in range(0,len(bank.validation),batch_size):
        idx=bank.validation[i:i+batch_size]
        b=bank.batch(idx)
        noise=torch.randn(len(idx),16,7,device='cuda',generator=g)
        t=torch.rand(len(idx),device='cuda',generator=g)
        path=sample_flow_matching_path(b['actions'],b['action_mask'],source_noise=noise,flow_time=t)
        y=forward(model,b,path.noisy_actions,t)
        errors.append(((y-path.target_velocity).square()*b['action_mask'].unsqueeze(-1)).sum((1,2)))
        den.append(b['action_mask'].sum(1)*7)
        # Reconstruct a0 at the given flow time. This is a held-out diagnostic only.
        est=path.noisy_actions[:,0,6]+(1-t)*y[:,0,6]
        gripper.append((est.sign()==b['actions'][:,0,6].sign()).float())
    e,d=[torch.cat(v).cpu().numpy().astype(float) for v in (errors,den)]
    rates={}
    for name in sorted(set(bank.val_suites)):
        m=np.array(bank.val_suites)==name;rates[name]=e[m].sum()/d[m].sum()
    ratios=[];alignment=[];phase=[]
    for i in range(0,len(bank.pairs),batch_size//2):
        pairs=bank.pairs[i:i+batch_size//2]
        y,a=contrast(model,bank,pairs,g)
        ratios.extend((y.norm(dim=1)/a.norm(dim=1)).tolist())
        alignment.extend(torch.nn.functional.cosine_similarity(y,a).tolist())
        phase.extend(x[2] for x in pairs)
    assert np.isfinite(ratios).all() and np.isfinite(e).all(),'nonfinite validation'
    model.train()
    return dict(step=step,loss=e.sum()/d.sum(),per_suite=rates,gripper_reconstruction=float(torch.cat(gripper).mean()),
        probe=dict(response_ratios=ratios,cosine=alignment,median_ratio=float(np.median(ratios)),
                   phases=phase,below_tenth=sum(x<.1 for x in ratios),pairs=len(ratios)))

def diagnose(snap,step):
    root=RUN/'diagnostics'/str(step)
    for i in [0,1,2,3,5,8,11,14]:
        subprocess.run([sys.executable,'-B','evaluation/evaluate_multitask.py','--checkpoint',str(snap),
                        '--output-dir',str(root),'--variant-index',str(i),'--rollout-index','0',
                        '--device','cuda','--execute-k','1','--action-samples','8','--no-video'],cwd=ROOT,check=True)
    checks=[read(p) for p in root.glob('*/*.json')]
    assert len(checks)==8 and all(r['checkpoint_step']==step and not r['invalid_action'] for r in checks)
    write(root/'summary.json',[{k:r[k] for k in ('suite','semantic_variant','success','failure_reason',
          'gripper_open_close_transition_count')} for r in checks])

def run(args):
    pilot=args.mode=='pilot';tune=args.mode=='tune'
    size=args.batch
    torch.manual_seed(20261216);np.random.seed(20261216);random.seed(20261216)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    assert torch.cuda.is_available()
    idx=DATA/f'{args.mode}_index.json'
    stats=NormalizationStats.from_dict(read(idx)['stats'])
    model,tok,_,base=load_pretrained_model(device='cuda',action_horizon=16,stats=stats)
    model.flow_time_sampling='low_t_focus'
    if tune:
        init=torch.load(args.init,map_location='cpu',weights_only=False)
        assert init['model_config']['action_horizon']==16 and init['normalization_stats']==stats.to_dict()
        model.load_state_dict(init['model_state_dict'],strict=True)
        del init
    bank=FrameBank(args.mode,tok,stats)
    total,warm,interval=(12,3,6) if pilot else (30000,750,1000) if tune else (120000,3000,1000)
    snapshots=[total] if pilot else list(range(20000,30001,2000)) if tune else list(range(80000,120001,5000))
    lrs=(3e-6,1e-6,1e-5) if tune else (3e-5,1e-5,1e-4)
    groups=[list(fn()) for fn in (model.vision_backbone_parameters,model.language_backbone_parameters,model.new_module_parameters)]
    assert sum(len(g) for g in groups)==len(list(model.parameters()))
    opt=torch.optim.AdamW([{'params':g,'lr':r} for g,r in zip(groups,lrs)],weight_decay=1e-4,fused=True)
    cfg=dict(profile=args.mode,physical_batch_size=size,effective_batch_size=64,gradient_accumulation=64//size,
             backbone_lr=lrs[0],language_lr=lrs[1],new_module_lr=lrs[2],source_sha256=sha(args.init or BASE_CHECKPOINT),
             index_sha256=sha(idx),flow_time_sampling=model.flow_time_sampling,warmup_steps=warm,
             max_optimizer_steps=total,action_horizon=16,execute_k=1,gradient_clip=1.,weight_decay=1e-4,
             snapshot_steps=snapshots,pair_loss=args.pair_loss,tf32=True,seed=20261216)
    out=args.output.resolve();out.mkdir(exist_ok=True,parents=True)
    resume=out/'resume.pt';config=out/'training_config.json';metrics=out/'training_metrics.json'
    meta={**base['model_config'],'action_horizon':16,'libero_rotate_180':False,'flow_time_sampling':model.flow_time_sampling,'num_flow_steps':5}
    source_step=base['step'];del base
    def payload(step,val):
        return dict(format='mini-vla-multitask-finetune',model_state_dict=model.state_dict(),model_config=meta,
                    normalization_stats=stats.to_dict(),optimizer_step=step,validation_loss=val,
                    source_pretrained_step=source_step,training_config=cfg)
    def recover():
        r=torch.load(resume,map_location='cpu',weights_only=False)
        assert cfg==r['config']
        model.load_state_dict(r['model']);opt.load_state_dict(r['optimizer'])
        torch.set_rng_state(r['torch']);torch.cuda.set_rng_state(r['cuda'])
        random.setstate(r['python']);np.random.set_state(r['numpy'])
        assert r['next_step']==r['step']+1 and np.array_equal(bank.sample(r['next_step'],tune),r['next_indices'])
        print('Recovered step',r['step'],flush=True)
        return r['step'],r['history'],r['elapsed']
    if resume.exists():
        start,hist,elapsed=recover()
    else:
        write(config,cfg);start=0;elapsed=0
        initial=validate(model,bank,size,0)
        hist=dict(status='running',validation=[initial],best_step=0,best_validation_loss=initial['loss'])
        save(payload(0,initial['loss']),out/'best_checkpoint.pt')
        write(metrics,hist)
    print('CONFIG',json.dumps(cfg),flush=True)
    t0=time.monotonic()
    log=out/'steps.jsonl'
    if log.exists():
        old=log.read_bytes().splitlines(keepends=True)
        if len(old)>start:
            with (out/'interrupted_steps.jsonl').open('ab') as f:f.writelines(old[start:])
            log.write_bytes(b''.join(old[:start]))
        assert len(old)>=start
    else:assert not start
    model.train()
    if start in (10000,30000,60000) and args.mode=='main' and not (RUN/'diagnostics'/str(start)/'summary.json').exists():
        diagnose(out/'diagnostic.pt',start)
    with log.open('a',buffering=1) as f:
        for step in range(start+1,total+1):
            scale=step/warm if step<=warm else .1+.45*(1+math.cos(math.pi*(step-warm)/(total-warm)))
            for group,rate in zip(opt.param_groups,lrs):group['lr']=rate*scale*args.lr_scale
            opt.zero_grad(set_to_none=True)
            idxs=bank.sample(step,tune)
            values=[]
            for i in range(0,64,size):
                b=bank.batch(idxs[i:i+size])
                loss,_=model.flow_matching_loss(b)
                (loss*(size/64)).backward()
                values.append(loss.detach())
            aux=torch.zeros((),device='cuda')
            if args.pair_loss:
                pairs=random.Random(step+104).sample(bank.pairs,8)
                model.eval()
                pred,truth=contrast(model,bank,pairs)
                aux=(pred-truth).square().mean()*.1
                aux.backward()
                model.train()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            combined=torch.stack(values).mean()+aux.detach()
            v,gn,av=torch.stack([combined,norm,aux.detach()]).tolist()
            if not math.isfinite(v):raise FloatingPointError('nonfinite training loss')
            opt.step()
            wall=elapsed+time.monotonic()-t0
            row=dict(step=step,loss=v,lr=opt.param_groups[-1]['lr'],gradient_norm=gn,auxiliary=av,seconds=wall)
            f.write(json.dumps(row)+'\n')
            if step%100==0 or pilot or step==1:print(row,flush=True)
            if step%interval:continue
            val=validate(model,bank,size,step)
            print('validation',step,val['loss'],val['per_suite'],'probe median',val['probe']['median_ratio'],flush=True)
            hist['validation'].append(val)
            if val['loss']<hist['best_validation_loss']:
                hist.update(best_step=step,best_validation_loss=val['loss'])
                save(payload(step,val['loss']),out/'best_checkpoint.pt')
            if step in snapshots:
                save(payload(step,val['loss']),out/f'step_{step}.pt')
            diag=args.mode=='main' and step in (10000,30000,60000)
            if diag:save(payload(step,val['loss']),out/'diagnostic.pt')
            f.flush();os.fsync(f.fileno())
            hist.update(last_step=step,elapsed_seconds=elapsed+time.monotonic()-t0,
                        peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,next_step=step+1,
                      next_indices=bank.sample(step+1,tune),history=hist,elapsed=hist['elapsed_seconds'],config=cfg,
                      torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()),resume)
            write(metrics,hist)
            if diag:
                torch.cuda.empty_cache()
                diagnose(out/'diagnostic.pt',step)
            if pilot and step==6:
                original=next(model.parameters()).detach().clone()
                with torch.no_grad():next(model.parameters()).zero_()
                rstep,_,_=recover()
                assert rstep==6 and torch.equal(original,next(model.parameters()))
    assert hist['last_step']==total
    hist['status']='complete';write(metrics,hist)
    print('COMPLETE',args.mode,hist['best_step'],hist['peak_GiB'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['pilot','main','tune'])
    p.add_argument('--batch',type=int,required=True,choices=[64,32,16])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--init',type=Path)
    p.add_argument('--lr-scale',type=float,default=1.)
    p.add_argument('--pair-loss',action='store_true')
    run(p.parse_args())
