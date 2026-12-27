from experiment import *
import tempfile
def run():
    inspect_render(PROJECT)
    command('tests','-m','pytest','-q','-p','no:cacheprovider','tests')
    trials={}
    for batch in (64,32,16):
        with tempfile.TemporaryDirectory(dir='/dev/shm' if Path('/dev/shm').exists() else RUN/'tmp') as d:
            out=RUN/'tmp/test64' if batch==64 else Path(d)/'trial'
            if not (out/'training_metrics.json').exists() or read(out/'training_metrics.json')['status']!='complete':
                command(f'pilot{batch}','train_v3.py','pilot','--batch',batch,'--output',out,
                        *(['--pair-loss'] if batch==16 else []))
            data=read(out/'training_metrics.json')
            assert data['last_step']==12 and data['status']=='complete'
            assert 'Recovered step 6' in (LOGS/f'pilot{batch}.log').read_text()
            trials[batch]=data['peak_GiB']
            if batch==16:assert all(json.loads(s)['auxiliary']>0 for s in (out/'steps.jsonl').read_text().splitlines())
    checkpoint=RUN/'tmp/test64/step_12.pt'
    command('batch_equivalence','training/probe_cuda.py','--checkpoint',checkpoint)
    suites={}
    for name,i in zip(TASK_COUNTS,[0,2,3,5]):
        out=RUN/'pilot_rollouts'/name
        eval_one(PROJECT,'pilot_eval_'+name,checkpoint,out,'--variant-index',i,'--rollout-index',0)
        row,=list((out/name).glob('*.json'))
        r=read(row)
        assert r['action_horizon']==16 and r['execution_k']==1 and not r['invalid_action']
        assert r['checkpoint_step']==12 and r['evaluation_config']['checkpoint_sha256']==digest(checkpoint)
        suites[name]=dict(steps=r['final_step'],success=r['success'])
    write(RUN/'preflight_training.json',dict(peak_GiB=trials,chosen=64,suites=suites))
if __name__=='__main__':run()
