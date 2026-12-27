"""Fixed-noise inference on held-out expert frames. GPU stage only."""
import os
if __name__=='__main__' and os.getenv('V4_GPU_CONFIRMED')!='yes':raise SystemExit('GPU confirmation missing')
import torch,h5py,numpy as np,sys
from index_v3 import DATA,ROOT,path_for,read,write,valid_lengths
from training.model_setup import load_pretrained_model,NormalizationStats
from training.downstream_dataset import IMAGE_MEAN,IMAGE_STD
from phases_v4 import labels
from collections import defaultdict
@torch.inference_mode()
def main():
    idx=read(DATA/'main_index.json')
    stats=NormalizationStats.from_dict(idx['stats'])
    model,tok,_,base=load_pretrained_model(device='cuda',stats=stats,action_horizon=16)
    assert all(torch.equal(w.cpu(),base['model_state_dict'][k]) for k,w in model.state_dict().items())
    model.eval()
    out={};inputs=[]
    for row in idx['rows']:
        if row['split']!='validation':continue
        with h5py.File(path_for(row)) as h:
            g=h['episodes'][row['id']];a=g['action'][:];l=labels(a,row['i'])
            lengths=valid_lengths(len(a),row['exclude'])
            for phase in np.unique(l):
                ids=np.flatnonzero((l==phase)&(lengths>0))
                if not len(ids):continue
                t=ids[len(ids)//2]
                inputs.append((row['suite']+'/'+phase,row['instruction'],g['base_rgb'][t],g['wrist_rgb'][t],g['state'][t],a[t:t+lengths[t]]))
    for name in ['base']+sys.argv[1:]:
        payload=base if name=='base' else torch.load(name,map_location='cpu',weights_only=False)
        if name!='base':assert payload['normalization_stats']==stats.to_dict()
        model.load_state_dict(payload['model_state_dict'],strict=True)
        gen=torch.Generator(device='cuda').manual_seed(42)
        scores=defaultdict(list)
        for j in range(0,len(inputs),32):
            rows=inputs[j:j+32];phase,lang,im1,im2,s,actions=zip(*rows)
            enc=tok(list(lang),max_length=32,padding='max_length',truncation=True,return_tensors='pt')
            def rgb(x):
                u=torch.tensor(np.stack(x),device='cuda').float()/255
                return ((u-u.new_tensor(IMAGE_MEAN))/u.new_tensor(IMAGE_STD)).permute(0,3,1,2)
            kwargs=dict(base_rgb=rgb(im1),wrist_rgb=rgb(im2),state=stats.normalize_state(torch.tensor(np.stack(s),device='cuda',dtype=torch.float32)),input_ids=enc.input_ids.cuda(),attention_mask=enc.attention_mask.cuda())
            noise=torch.randn(len(rows),16,7,device='cuda',generator=gen)
            pred=model.sample_actions(**kwargs,initial_noise=noise.clone())
            if j==0:
                mem,mask=model.encode_observation(**kwargs);x=noise.clone()
                for step in range(5):
                    x=x+.2*model.velocity_field(x,x.new_full((len(rows),),step/5),mem,mask,torch.ones(len(rows),16,device='cuda',dtype=torch.bool))
                torch.testing.assert_close(pred,stats.inverse_action(x,threshold_gripper=True),atol=1e-4,rtol=1e-4)
            for tag,y,a in zip(phase,pred.cpu().numpy(),actions):
                err=np.abs(y[:len(a)]-a);trans=np.flatnonzero(np.diff(a[:,6]))+1
                scores[tag].append([*err[0,:3],err[0,:6].mean(),err[:,:6].mean(),float(err[0,6]==0),len(trans),int((err[trans,6]==0).sum())])
        out[name]={}
        for k,values in scores.items():
            a=np.array(values);total=a[:,6].sum()
            out[name][k]=dict(n=len(a),xyz_first=a[:,:3].mean(0).tolist(),mae_first=a[:,3].mean(),mae_chunk=a[:,4].mean(),gripper=a[:,5].mean(),switches=int(total),switch_acc=a[:,7].sum()/total if total else None)
        write(ROOT.parent/'reports/offline_partial.json',out)
    write(ROOT.parent/'reports/offline.json',out)
if __name__=='__main__':main()
