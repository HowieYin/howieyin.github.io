"""Real digits experiment: MC Dropout prediction uncertainty.

Run: python3 experiment.py --out results
Requires numpy, scikit-learn, torch. CPU-only; no OOD claim.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn


class DropNet(nn.Module):
    def __init__(self, p=0.35):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 96), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(96, 64), nn.ReLU(),
                                 nn.Dropout(p), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x)


def metrics(y, pred):
    cm = confusion_matrix(y.numpy(), pred.numpy(), labels=np.arange(10))
    per_class=[]
    for c in range(10):
        tp=int(cm[c,c]); fn=int(cm[c].sum()-tp); fp=int(cm[:,c].sum()-tp)
        tn=int(cm.sum()-tp-fn-fp); p=tp/max(tp+fp,1); r=tp/max(tp+fn,1)
        per_class.append(dict(label=c,TP=tp,FP=fp,TN=tn,FN=fn,
                              precision=p,recall=r,f1=2*p*r/max(p+r,1e-30)))
    return dict(correct=int((pred==y).sum()),total=len(y),
                accuracy=float((pred==y).float().mean()),
                macro_precision=float(np.mean([r["precision"] for r in per_class])),
                macro_recall=float(np.mean([r["recall"] for r in per_class])),
                macro_f1=float(np.mean([r["f1"] for r in per_class])),
                confusion_matrix=cm.tolist(),per_class=per_class)


def shift_right(images, pixels=2):
    result=torch.zeros_like(images)
    result[:,:,:,pixels:]=images[:,:,:,:-pixels]
    return result


def train(model,x,y,ids,seed):
    torch.manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=0.003)
    history=[]
    for _ in range(60):
        model.train(); perm=torch.randperm(len(ids)); total=0.
        for batch in perm.split(64):
            idx=ids[batch.numpy()]
            loss=nn.functional.cross_entropy(model(x[idx]),y[idx])
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(idx)
        history.append(total/len(ids))
    return history


def one_passes(model,x,samples=80):
    model.train()  # activate Dropout while keeping no gradients below
    probs=[]
    with torch.no_grad():
        for _ in range(samples):
            probs.append(nn.functional.softmax(model(x),dim=1))
    return torch.stack(probs)


def uncertainty(y, probabilities, clean_pred):
    mean=probabilities.mean(0)
    predictive_entropy=-(mean*mean.clamp_min(1e-12).log()).sum(1)
    expected_entropy=-(probabilities*probabilities.clamp_min(1e-12).log()).sum(2).mean(0)
    mutual_information=predictive_entropy-expected_entropy
    sample_pred=probabilities.argmax(2)
    variation=(sample_pred != sample_pred[0]).float().mean(0)
    pred=mean.argmax(1)
    return dict(pred=pred.tolist(),confidence=mean.max(1).values.tolist(),
                predictive_entropy=predictive_entropy.tolist(),
                expected_entropy=expected_entropy.tolist(),
                mutual_information=mutual_information.tolist(),
                variation_ratio=variation.tolist(),
                metric=metrics(y,pred),
                clean_correct=(clean_pred==y).tolist())


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=load_digits()
    raw=data.images.astype(np.float32)
    x=torch.tensor(raw[:,None]/16); y=torch.tensor(data.target,dtype=torch.long)
    train_ids,test_ids=train_test_split(np.arange(len(y)),test_size=.25,
                                        random_state=42,stratify=data.target)
    xt,yt=x[test_ids],y[test_ids]
    shifted=shift_right(xt,2)
    seeds=[7,19,31]; all_results={}; all_curves=[]
    for seed in seeds:
        model=DropNet(.35)
        history=train(model,x,y,train_ids,seed)
        model.eval()
        with torch.no_grad():
            clean_logits=model(xt)
            clean_pred=clean_logits.argmax(1)
            shifted_logits=model(shifted)
            shifted_pred=shifted_logits.argmax(1)
        clean=metrics(yt,clean_pred)
        # Deterministic softmax confidence can be high even where the model is wrong.
        clean_softmax=nn.functional.softmax(clean_logits,1)
        deterministic=dict(confidence=clean_softmax.max(1).values.tolist(),
                           entropy=(-(clean_softmax*clean_softmax.clamp_min(1e-12).log()).sum(1)).tolist())
        mc_clean=uncertainty(yt,one_passes(model,xt),clean_pred)
        mc_shift=uncertainty(yt,one_passes(model,shifted),shifted_pred)
        all_results[str(seed)]=dict(clean=clean,history=history,
                                     deterministic=deterministic,
                                     mc_clean=mc_clean,mc_shift=mc_shift,
                                     params=sum(p.numel() for p in model.parameters()))
        torch.save(model.state_dict(),out/f"model-{seed}.pt")
        for name,record in (("clean",mc_clean),("shifted",mc_shift)):
            ent=np.array(record["predictive_entropy"]); mi=np.array(record["mutual_information"])
            correct=np.array(record["clean_correct"],dtype=bool)
            all_curves.extend(dict(seed=seed,condition=name,accuracy=record["metric"]["accuracy"],
                                   mean_entropy=float(ent.mean()),mean_mi=float(mi.mean()),
                                   correct_entropy=float(ent[correct].mean()),
                                   wrong_entropy=float(ent[~correct].mean()) if (~correct).any() else 0.,
                                   correct_mi=float(mi[correct].mean()),
                                   wrong_mi=float(mi[~correct].mean()) if (~correct).any() else 0.)
                             for _ in [0])
    # One fixed model supplies per-sample files and uncertainty ranking for readable figures.
    chosen=all_results["7"]
    clean_ent=np.array(chosen["mc_clean"]["predictive_entropy"])
    shifted_ent=np.array(chosen["mc_shift"]["predictive_entropy"])
    order=np.argsort(clean_ent)[-5:][::-1].copy()
    sample=dict(dataset_id=test_ids[order].tolist(),label=yt[order].tolist(),
                clean_prediction=[chosen["mc_clean"]["pred"][i] for i in order],
                clean_entropy=clean_ent[order].tolist(),
                clean_confidence=[chosen["mc_clean"]["confidence"][i] for i in order],
                shifted_entropy=shifted_ent[order].tolist(),
                shifted_prediction=[chosen["mc_shift"]["pred"][i] for i in order],
                clean=xt[order,0].tolist(),shifted=shifted[order,0].tolist())
    result=dict(config=dict(seeds=seeds,epochs=60,batch_size=64,lr=.003,dropout=.35,
                            mc_samples=80,split_seed=42,train=len(train_ids),test=len(test_ids),
                            dataset="sklearn load_digits; 8x8; raw/16; shift-right-2 condition",
                            input_sha256=hashlib.sha256(raw.tobytes()+data.target.tobytes()).hexdigest(),
                            torch=torch.__version__,numpy=np.__version__,sklearn=sklearn.__version__,
                            python=platform.python_version(),device="CPU",threads=1),
                models=all_results,curves=all_curves,samples=sample,
                split=dict(train=train_ids.tolist(),test=test_ids.tolist()))
    (out/"results.json").write_text(json.dumps(result,indent=2))
    print("clean accuracy", {s:r["clean"]["correct"] for s,r in all_results.items()},flush=True)
    print("entropy",[(r["seed"],r["condition"],r["mean_entropy"],r["mean_mi"]) for r in all_curves],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("results"))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);run(args.out)
