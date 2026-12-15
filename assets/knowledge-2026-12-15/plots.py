"""Audit saved predictions and create measured figures for both articles."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import cue, load_data, operator
from sklearn.metrics import confusion_matrix

root = Path(__file__).resolve().parent
out = root / "results"
plt.rcParams.update({"font.size":11, "svg.fonttype":"none", "axes.spines.top":False,
                     "axes.spines.right":False, "figure.facecolor":"white"})
colors = ["#3a6ba5", "#dc8147", "#3b8e77"]
a = pd.read_csv(out/"a_summary.csv")
ap = pd.read_csv(out/"a_predictions.csv")
b = pd.read_csv(out/"b_metrics.csv")
bp = pd.read_csv(out/"b_predictions.csv")
op = pd.read_csv(out/"operator.csv")

def save(fig, name):
    fig.savefig(out/f"{name}.svg", bbox_inches="tight")
    svg = out/f"{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    fig.savefig(out/f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

# Independent audits reconstruct counts from saved sample-level predictions.
audit = []
for (seed, mode), part in ap.groupby(["seed", "mode"]):
    for condition, rows in [("clean", part[(part.dy==0)&(part.dx==0)]),
                            ("shifted", part[(part.dy!=0)|(part.dx!=0)])]:
        cm = confusion_matrix(rows.label, rows.pred, labels=np.arange(10))
        assert cm.sum() == len(rows)
        summary = a[(a.seed==seed)&(a["mode"]==mode)].iloc[0]
        assert abs(np.trace(cm)/cm.sum()-summary[f"{condition}_accuracy"]) < 1e-12
        for cls in range(10):
            tp = int(cm[cls, cls])
            fp, fn = int(cm[:, cls].sum()-tp), int(cm[cls].sum()-tp)
            tn = int(cm.sum()-tp-fp-fn)
            p, r = tp/max(1,tp+fp), tp/max(1,tp+fn)
            audit.append(dict(seed=seed, mode=mode, condition=condition, cls=cls,
                              TP=tp,FP=fp,TN=tn,FN=fn, Precision=p,Recall=r,
                              F1=2*p*r/(p+r) if p+r else 0))
for row in b.to_dict("records"):
    part = bp[(bp.seed==row["seed"])&(bp["mode"]==row["mode"])&
              (bp.condition==row["condition"])]
    cm = confusion_matrix(part.label, part.pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    assert [tp,fp,tn,fn] == [row[k] for k in ["TP","FP","TN","FN"]]
pd.DataFrame(audit).to_csv(out/"a_class_metrics.csv", index=False)
paired = []
for (seed, mode), part in bp.groupby(["seed", "mode"]):
    scores = part.pivot(index="sample_id", columns="condition", values="odd_score")
    preds = part.pivot(index="sample_id", columns="condition", values="pred")
    paired.append(dict(seed=seed,mode=mode,
                      aligned_reversed_flips=int((preds.aligned!=preds.reversed).sum()),
                      mean_score_change=float((scores.aligned-scores.reversed).abs().mean())))
pd.DataFrame(paired).to_csv(out/"b_paired.csv", index=False)

fig, axes = plt.subplots(1,2,figsize=(11.8,4.3),layout="constrained")
labels = ["Clean accuracy", "Shift accuracy", "Consistency", "Joint correct"]
keys = ["clean_accuracy","shifted_accuracy","consistency","joint_correct"]
for j, mode in enumerate(["plain","blur","augmented"]):
    v = a[a["mode"]==mode][keys].values*100
    pos = np.arange(4)+(j-1)*.23
    axes[0].bar(pos,v.mean(0),.22,color=colors[j],label=mode)
    axes[0].errorbar(pos,v.mean(0),yerr=np.vstack([v.mean(0)-v.min(0),v.max(0)-v.mean(0)]),
                     fmt="none",ecolor="#333",capsize=3)
axes[0].set_xticks(np.arange(4),labels,rotation=18)
axes[0].set_ylim(0,105); axes[0].set_ylabel("Percent (3 seeds; whiskers = min/max)")
axes[0].legend(loc="lower left")
axes[0].set_title("Same trainable parameters; four 1-pixel shifts")
for j, mode in enumerate(["plain","blur"]):
    v = op[op["mode"]==mode].phase_mae
    axes[1].hist(v,bins=35,alpha=.65,color=colors[j],label=f"{mode}: mean {v.mean():.5f}")
axes[1].set_title("Fixed Sobel + ReLU: sampling-phase sensitivity")
axes[1].set_xlabel("MAE after 1-pixel circular shift (no coarse alignment)")
axes[1].set_ylabel("Images (N = 1,797)"); axes[1].legend()
save(fig,"anti-aliasing-metrics")

data, canvas = load_data()
sid = int(data["test_ids"][0])
fig, axes = plt.subplots(2,4,figsize=(11.8,5.4),layout="constrained")
for j, (title, im) in enumerate([
        ("Real digit", canvas[sid,0]),
        ("Shift right by 1", torch.roll(canvas[sid,0],1,-1)),
        ("Plain downsample", operator(canvas[sid:sid+1],False)[0,0]),
        ("Blur downsample", operator(canvas[sid:sid+1],True)[0,0])]):
    axes[0,j].imshow(im,cmap="gray",interpolation="nearest")
    axes[0,j].set_title(title); axes[0,j].axis("off")
xx=np.arange(80)
axes[1,0].plot(xx,np.cos(.8*np.pi*xx),lw=1,label="0.8 pi")
axes[1,0].plot(xx,np.cos(.2*np.pi*xx),lw=1,label="0.2 pi")
axes[1,0].set_xlim(0,16); axes[1,0].set_title("Teaching signal: dense samples"); axes[1,0].legend(fontsize=9)
axes[1,1].plot(np.arange(12),np.cos(.8*np.pi*(2*np.arange(12))),"o-",label="high frequency")
axes[1,1].plot(np.arange(12),np.cos(.2*np.pi*(2*np.arange(12))),"x--",label="low frequency")
axes[1,1].set_title("Stride 2: identical sampled values"); axes[1,1].legend(fontsize=9)
w=np.linspace(0,np.pi,256)
axes[1,2].plot(w/np.pi,np.cos(w/2)**2,color=colors[1])
axes[1,2].axvline(.5,color="#777",ls="--")
axes[1,2].set_xlabel("Frequency / pi"); axes[1,2].set_ylabel("Amplitude gain")
axes[1,2].set_title("Binomial-3 attenuates, not brick-wall")
axes[1,3].axis("off")
axes[1,3].text(.05,.75,"Dense Conv + ReLU\n       ↓\nFixed low-pass filter\n       ↓\nTake every second pixel",fontsize=15,va="top")
save(fig,"sampling-intuition")

fig, axes = plt.subplots(1,2,figsize=(11.8,4.5),layout="constrained")
kinds=["absent","aligned","reversed","random","cue-only"]
for j,mode in enumerate(["clean-trained","cue-trained"]):
    vals=np.stack([b[(b["mode"]==mode)&(b.condition==kind)].Accuracy.values for kind in kinds])*100
    pos=np.arange(5)+(j-.5)*.31
    axes[0].bar(pos,vals.mean(1),.30,color=colors[j],label=mode)
    axes[0].errorbar(pos,vals.mean(1),yerr=np.stack([vals.mean(1)-vals.min(1),vals.max(1)-vals.mean(1)]),
                     fmt="none",ecolor="#333",capsize=3)
    scores=bp[(bp["mode"]==mode)&(bp.seed==7)].pivot(index="sample_id",columns="condition",values="odd_score")
    axes[1].scatter(scores.aligned,scores.reversed,s=13,alpha=.5,color=colors[j],label=mode)
axes[0].set_xticks(np.arange(5),kinds,rotation=22)
axes[0].set_ylabel("Accuracy (%) / 3 seeds, min/max whiskers"); axes[0].set_ylim(0,105)
axes[0].axhline(50,color="#777",ls="--"); axes[0].legend(loc="lower left")
axes[0].set_title("450 held-out digit IDs; fixed threshold = 0.5")
axes[1].plot([0,1],[0,1],color="#777",ls="--")
axes[1].set_xlabel("P(odd), aligned cue"); axes[1].set_ylabel("P(odd), reversed cue")
axes[1].set_title("Paired cue intervention / seed 7"); axes[1].legend()
save(fig,"shortcut-metrics")

# Select the strongest measured paired prediction change, transparently.
part=bp[(bp.seed==7)&(bp["mode"]=="cue-trained")]
scores=part.pivot(index="sample_id",columns="condition",values="odd_score")
sid=int((scores.aligned-scores.reversed).abs().idxmax())
fig,axes=plt.subplots(1,5,figsize=(11.8,3),layout="constrained")
for ax,kind in zip(axes,kinds):
    im=cue(canvas[sid:sid+1],data["labels"][sid:sid+1]%2,kind)[0,0]
    # "random" condition is constructed over the whole test list, not reseeded for one item.
    if kind=="random":
        index=np.where(data["test_ids"]==sid)[0][0]
        im=cue(canvas[data["test_ids"]],data["labels"][data["test_ids"]]%2,kind)[index,0]
    ax.imshow(im,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
    ax.set_title(f"{kind}\nP(odd)={scores.loc[sid,kind]:.3f}"); ax.axis("off")
fig.suptitle(f"Selected largest score change / seed 7 / sample ID {sid} / true digit {data['labels'][sid]}")
save(fig,"corner-interventions")
(out/"selected_sample.json").write_text(json.dumps(dict(sample_id=sid,digit=int(data["labels"][sid]),seed=7,
                                                          selection="max absolute aligned/reversed odd score change")))
print("PASS: independent count audits, paired sample joins, four measured figures")
print(a.groupby("mode")[keys].agg(["mean","min","max"]).to_string())
print(b.groupby(["mode","condition"]).Accuracy.agg(["mean","min","max"]).to_string())
print(pd.DataFrame(paired).to_string(index=False))
