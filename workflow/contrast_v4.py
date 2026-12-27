"""Prespecified K x N controls for the first successful setting. No reranking."""
import runner as r
import os
def main():
    if os.environ.get('V4_GPU_CONFIRMED')!='yes':raise SystemExit('GPU confirmation missing')
    original=r.run
    def restricted(label,*args,**kwargs):
        if '--concurrency' in args:args=(*args[:-1],min(4 if model=='m95' else 2,args[-1]))
        return original(label,*args,**kwargs)
    r.run=restricted
    model=os.getenv('CONTRAST_MODEL','m80')
    assert model in ('m60','m80','m95')
    scores=[]
    for kn in [(12,2),(12,8),(1,2),(1,8)]:
        row=r.evaluate(model,kn)
        scores.append(row)
    paired={f'{a}-{b}':r.compare(scores[a],scores[b]) for a,b in [(0,2),(1,3),(0,1),(2,3)]}
    r.write(r.REPORT/f'contrast{model[1:]}.json',dict(scores=scores,paired=paired))
if __name__=='__main__':main()
