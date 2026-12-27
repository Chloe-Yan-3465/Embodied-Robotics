"""Offline checks with historical logs and mock policy results, never starts MuJoCo."""
import ast,sys,unittest,hashlib,os,tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np
import runner as r
from trace_v4 import Trace
from phases_v4 import weights
from delivery import render
from sampling_v4 import Sampler,QUOTAS
from types import SimpleNamespace as NS

class Tests(unittest.TestCase):
    def test_sources(self):
        for p in [*r.RUN.glob('*.py'),*r.PROJECT.rglob('*.py')]:compile(p.read_bytes(),str(p),'exec')
        tree=ast.parse((r.PROJECT/'benchmark/generate_pilot_demonstrations.py').read_text())
        wanted=next(ast.literal_eval(s.value) for s in tree.body if isinstance(s,ast.Assign) and getattr(s.targets[0],'id','')=='EXPECTED_FROZEN_HASHES')
        self.assertTrue(wanted)
        for file,digest in wanted.items():self.assertEqual(r.digest(r.PROJECT/file),digest)
        self.assertEqual(r.digest(r.PROJECT/'evaluation/evaluate_multitask.py'),r.digest(r.V3/'project/evaluation/evaluate_multitask.py'))
    def test_schedule(self):
        self.assertEqual([len(r.jobs(k)) for k in (1,3,10)],[17,51,90])
        self.assertEqual(len(r.GRID),24)
        for m,n in zip('ABCD',[12,8,12,9]):
            total,warm,early,late=r.schedule(m)
            self.assertEqual(len(late),n);self.assertEqual(late[-1],total)
            self.assertTrue(all(3*t>=total and t%1000==0 for t in late))
            self.assertTrue(all(3*t<total for t in early))
            self.assertLess(late[0]-total/3,1000)
            self.assertEqual(r.full_steps(total,early+late,early[0]),[early[0]]+late)
            self.assertIn(total-1000,r.full_steps(total,late+[total-1000],late[0]))
    def test_search(self):
        def fake(name,kn=r.DEFAULT,depth=10,tag='search'):
            return dict(id=name,k=kn[0],n=kn[1],mean=.6 if depth==10 else .99,rates=[.6]*4,count=len(r.jobs(depth)))
        with patch.object(r,'evaluate',side_effect=fake),patch.object(r,'write'),patch.object(r,'notify'):
            rows=r.search()
            self.assertTrue(rows and all(x['count']==90 and x['mean']==.6 for x in rows))
            self.assertEqual({x['id'] for x in rows},set(r.MODELS))
        with patch.object(r,'evaluate',side_effect=[{'mean':.99},{'mean':.89}]) as f,patch.object(r,'write'):
            self.assertFalse(r.stable(dict(rows[0],mean=.91)))
            self.assertEqual([c.kwargs['tag'] for c in f.call_args_list],['repeat1','repeat2'])
    def test_history(self):
        d=r.read(r.V3/'evaluation/main/80000/multitask_results.json')
        a=r._aggregate(d['results']);self.assertAlmostEqual(a['mean_task_success_rate'],.7666666666666667)
        j=r.extra_jobs(d['results'])
        self.assertEqual(len(set(x['seed'] for x in j)),360)
        self.assertTrue(all(x['seed']>10 and x['audit'] and x['split']=='train' for x in j))
        self.assertEqual(r.digest(r.MODELS['m60']),r.read(next((r.V3/'diagnostics/60000').glob('*/*.json')))['evaluation_config']['checkpoint_sha256'])
    def test_cached_full_readonly(self):
        old=r.V3/'evaluation/main/80000'
        variants=[]
        for i in range(17):
            index=sum(10 if k==2 else 5 for k in range(i))
            row=r.read(old/'multitask_results.json')['results'][index]
            prefix=next(p.name.split('_seed_')[0] for p in (old/row['suite']).glob('*_seed_1_*.json') if r.read(p)['semantic_variant']==row['semantic_variant'])
            variants.append(dict(suite=row['suite'],semantic_variant=row['semantic_variant'],episode_prefix=prefix))
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,'RUN',Path(tmp)),patch.object(r,'write'),patch.object(r,'record'),patch.object(r,'run',side_effect=AssertionError('unexpected worker')),patch('evaluation.evaluate_multitask._variant_list',return_value=variants):
            target=Path(tmp)/'evaluation/cache/m80_k1_n8'
            target.parent.mkdir(parents=True);target.symlink_to(old)
            res=r.evaluate('m80',tag='cache')
            self.assertEqual(res['count'],90)
            self.assertAlmostEqual(res['mean'],23/30)
    def test_report(self):
        row=dict(tag='archive',id='m80',k=1,n=8,count=90,mean=23/30,rates=[.9,.8,.9,28/60],file=str(r.V3/'evaluation/main/80000/multitask_results.json'))
        import delivery
        with patch.object(delivery,'read',side_effect=lambda p:dict(quick=[row],mid=[row]) if p.name=='search.json' else r.read(p)):
            doc=render([row],row,row,row,row,'测试')
        self.assertIn(r'76.67\%',doc)
    def test_weights(self):
        x=np.ones((156,7));x[57:66,:3]=0;x[84:104,:3]=0
        w=weights(x,5);self.assertEqual((w[60],w[95],w[104]),(1,.2,3))
        np.testing.assert_array_equal(weights(x,0),np.ones(156))
        s=Sampler();s.groups={i:[(np.arange(200)+1000*i,[],[])] for i in range(17)}
        s.canonical={i:1000*i for i in range(5,17)};s.paired=[{i:s.groups[i][0] for i in (0,1)}]
        s.extra=[(np.arange(20)+18000,[],[])];s.new_count=13
        for i in range(1,21):
            np.testing.assert_array_equal(np.bincount(s.sample(i)//1000),QUOTAS)
            self.assertEqual(sum(s.sample(i,True)>=18000),13)
    def test_trace(self):
        rows=r.read(r.V3/'evaluation/main/80000/multitask_results.json')['results']
        class Sample:
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return np.zeros((8,16,7))
        with tempfile.TemporaryDirectory() as tmp:
            for i,j in [(0,0),(2,10),(3,20),(5,30)]:
                t=rows[j]['task_state']
                task=NS(_task_state=lambda:t,environment=NS(scene=NS(eef_pose=lambda:([.02,.01,1.01],None)),controller=NS(target_position=np.zeros(3))))
                trace=Trace(task,i)
                for _ in range(50):trace.add(task,np.ones(7),np.ones((16,7)),0,Sample(),dict(state=np.zeros(9)))
                out=trace.save(Path(tmp)/'example.npz',False,'timeout')
                self.assertEqual(out['longest_still'],49)
                r.json.dumps(out)
if __name__=='__main__':unittest.main()
