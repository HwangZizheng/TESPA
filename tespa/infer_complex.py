"""Fit the locally reconstructed INFER auxiliary ComplEx on training facts."""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .infer_model import digest


def product(lhs, rel):
    a, b = lhs.chunk(2, dim=-1)
    c, d = rel.chunk(2, dim=-1)
    return torch.cat((a*c-b*d, a*d+b*c), dim=-1)


def triples(path,nr):
    true=np.unique(np.fromfile(path,"i4").reshape(-1,4)[:,:3],axis=0)
    inv=true[:,[2,1,0]].copy()
    inv[:,1]+=nr
    return np.concatenate((true,inv))


def logits(entity,relation,rows):
    return product(entity[rows[:,0]],relation[rows[:,1]])@entity.T


def regularizer(rows):
    loss=0.
    for tensor in rows:
        re,im=tensor.chunk(2,1)
        loss+=(re.square()+im.square()).clamp_min(1e-20).pow(1.5).sum()/len(tensor)
    return loss


@torch.inference_mode()
def valid_mrr(ent,rel,arr,filters,batchsize):
    ranks=[]
    for i in range(0,len(arr),batchsize):
        sub=arr[i:i+batchsize]
        batch=torch.tensor(sub,dtype=torch.long,device=ent.device)
        z=logits(ent,rel,batch)
        ar=torch.arange(len(batch),device=ent.device)
        target=z[ar,batch[:,2]].clone()
        row,col=[],[]
        for j,(h,r,_) in enumerate(sub):
            obs=filters[int(h),int(r)]
            row.extend([j]*len(obs))
            col.extend(obs)
        z[row,col]=-torch.inf
        ranks.append(1+(z>target[:,None]).sum(1).cpu().numpy())
    return float(np.mean(1./np.concatenate(ranks)))


def save(path,obj):
    tmp=path.with_suffix(path.suffix+".part")
    torch.save(obj,tmp)
    tmp.replace(path)


def main(a):
    ds=a.data_dir
    out=ds/"train_complex_rank1000"
    if a.smoke: out=out/"smoke"
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(1)
    torch.set_num_threads(2)
    if a.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(a.cuda_fraction)
        torch.backends.cuda.matmul.allow_tf32=True
    ne,nr=a.vocab
    train,valid=(triples(ds/(s+"_facts"),nr) for s in ("train","valid"))
    if a.smoke:
        train,valid=train[:16],valid[:8]
    ent=torch.nn.Parameter(torch.empty(ne,2000,device=a.device).normal_(std=.001))
    rel=torch.nn.Parameter(torch.empty(2*nr,2000,device=a.device).normal_(std=.001))
    optim=torch.optim.Adagrad((ent,rel),lr=.1,foreach=False)
    rows=torch.tensor(train,dtype=torch.long,device=a.device)
    filters=defaultdict(set)
    for h,r,o in np.concatenate((train,valid)).tolist(): filters[h,r].add(o)
    checkpoint=out/"latest.pt"
    config=dict(seed=1,rank=1000,regularizer="N3",penalty=.01,lr=.1,optimizer="AdaGrad",
                batch=a.batch,stop="max 50 epochs, validation every 3 epochs, patience 3 checks",
                data="train-only deduplicated static triples plus inverse directions",
                train_rows=len(train),valid_rows=len(valid),train_sha=digest(ds/"train_facts"),
                valid_sha=digest(ds/"valid_facts"),static_validation="filtered static MRR; filters use train+valid only",
                source="https://github.com/facebookresearch/kbc",device=a.device,smoke=a.smoke)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    start,best,bad=0,-1.,0
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location=a.device,weights_only=True)
        assert state["config"]==config
        with torch.no_grad(): ent.copy_(state["ent"]);rel.copy_(state["rel"])
        optim.load_state_dict(state["optim"])
        start,best,bad=state["epoch"],state["best"],state["bad"]
        if a.device=="cuda": torch.cuda.set_rng_state(state["rng"].cpu())
        else: torch.set_rng_state(state["rng"].cpu())
        del state
    for epoch in range(start+1,(1 if a.smoke else 50)+1):
        if bad>=3: break
        start_clock=time.perf_counter()
        permutation=torch.randperm(len(rows),device=ent.device)
        total=0.
        for j,idx in enumerate(permutation.split(a.batch)):
            batch=rows[idx]
            h,r,o=batch.T
            score=logits(ent,rel,batch)
            loss=F.cross_entropy(score,o)+.01*regularizer((ent[h],rel[r],ent[o]))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total+=float(loss.detach())*len(batch)
            if j and j%100==0: print("epoch",epoch,"examples",min(len(rows),(j+1)*a.batch),"sec",time.perf_counter()-start_clock,flush=True)
        dev=None
        if a.smoke or epoch%3==0 or epoch==50:
            dev=valid_mrr(ent,rel,valid,filters,a.batch)
            if dev>best:
                best,bad=dev,0
                save(out/"best_valid.model",{"embeddings.0.weight":ent.detach().cpu(),"embeddings.1.weight":rel.detach().cpu()})
            else: bad+=1
        if not a.smoke:
            save(checkpoint,dict(ent=ent.detach(),rel=rel.detach(),optim=optim.state_dict(),config=config,
                rng=torch.cuda.get_rng_state() if a.device=="cuda" else torch.get_rng_state(),
                epoch=epoch,best=best,bad=bad))
        report=dict(epoch=epoch,mean_loss=total/len(rows),valid_mrr=dev,best=best,bad=bad,
                    sec=time.perf_counter()-start_clock)
        print(report,flush=True)
        with (out/"epochs.jsonl").open("a",encoding="utf8") as f: print(json.dumps(report),file=f)
    (out/"completed.json").write_text(json.dumps(dict(best_valid_mrr=best,best_weights=digest(out/"best_valid.model"))),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=512)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--data-dir", type=Path, required=True, help="Train on another split expressed in INFER ids.")
    p.add_argument("--vocab", type=int, nargs=2, required=True, metavar=("ENTITIES","RELATIONS"))
    p.add_argument("--cuda-fraction", type=float, default=.23)
    main(p.parse_args())
