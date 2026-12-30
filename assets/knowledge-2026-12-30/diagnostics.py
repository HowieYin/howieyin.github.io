"""Rebuild the calibration figures and print gate and bin diagnostics."""
from pathlib import Path
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from temperature import digit_split, fit_classifier, run, scores, split_logits

def main(output):
    t, _ = run(7)
    _, _, z, y = split_logits(7)
    x, _, _, _, test = digit_split(7)
    pred = z.argmax(1)
    good = pred == y
    fig, axes = plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for temp, color, label in [(1,'#325a8a','Original'),(t,'#aa4e12','Calibrated')]:
        p = softmax(z/temp,axis=1)
        conf = p.max(1)
        hits, misses = -np.log(p[np.arange(len(y)),y])[good], -np.log(p[np.arange(len(y)),y])[~good]
        print(label,'correct/wrong mean NLL',hits.mean(),misses.mean())
        for cut in (.8,.9,.95,.99):
            accept = conf>=cut
            print('gate',cut,accept.sum(),sum(accept & ~good))
        bins = np.clip(np.ceil(10*conf).astype(int)-1,0,9)
        dots = []
        for b in np.unique(bins):
            m=bins==b
            dots.append((conf[m].mean(),good[m].mean(),m.sum()))
            print('bin',b,m.sum(),conf[m].mean(),good[m].mean())
        for xx,yy,n in dots:
            axes[0].scatter(xx,yy,s=10+n*.65,c=color,alpha=.65)
        axes[0].plot([],[],marker='o',ls='',c=color,label=label)
        axes[1].plot(np.arange(10)/10+.05,np.bincount(bins,minlength=10),marker='o',color=color,label=label)
    axes[0].plot([0,1],[0,1],ls='--',c='gray')
    axes[0].set(xlim=(0,1.02),ylim=(-.03,1.03),xlabel='Mean confidence in bin',ylabel='Fraction correct')
    axes[1].set(xlabel='Confidence bin midpoint',ylabel='Test images')
    for ax in axes: ax.legend()
    fig.savefig(output/'digits-reliability.png',dpi=155)
    plt.close(fig)
    before, after = (softmax(z/u,axis=1) for u in (1,t))
    wrong = np.flatnonzero((after.max(1)>=.95) & ~good)
    fig, axs = plt.subplots(1,len(wrong),figsize=(6,3.2),layout='constrained')
    for ax,i in zip(axs,wrong):
        print('mistake',i,test[i],y[i],pred[i],before[i,pred[i]],after[i,pred[i]],before[i,y[i]],after[i,y[i]])
        ax.imshow(x[test[i]].reshape(8,8),cmap='gray',interpolation='nearest',vmin=0,vmax=16)
        ax.set_title(f'True {y[i]}  /  predicted {pred[i]}')
        ax.set_xlabel(f'{before[i,pred[i]]:.1%}  →  {after[i,pred[i]]:.1%}');ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(output/'digits-errors.png',dpi=155)
    plt.close(fig)

def shifted_test():
    x,y,train,cal,test = digit_split(7)
    model = fit_classifier(x,y,train)
    shifted = np.zeros_like(x).reshape(-1,8,8)
    shifted[:,:,1:] = x.reshape(-1,8,8)[:,:,:-1]
    z = model.decision_function(shifted.reshape(-1,64)/16)
    t,_ = run(7)
    fit = minimize_scalar(lambda u: scores(z[cal],y[cal],np.exp(u))[2],
                          method='bounded', bounds=(-4,4))
    assert fit.success
    for temp in (1,t,np.exp(fit.x)):
        print('shift',temp,scores(z[test],y[test],temp))

def fixed_budget():
    _,_,z,y = split_logits(7)
    t,_ = run(7)
    correct = z.argmax(1)==y
    conf = np.array([softmax(z/temp,axis=1).max(1) for temp in (1,t)])
    order = np.argsort(-conf,axis=1,kind='stable')
    for budget in (166,250,317):
        a,b = [set(o[:budget]) for o in order]
        print('budget, exchanged, original/calibrated mistakes',budget,len(a-b),
              sum(~correct[list(a)]),sum(~correct[list(b)]))
        if budget==250 and a-b:
            for i in [min(a-b),min(b-a)]:
                print('swap',i,conf[:,i],correct[i])
    for scale in (1,t,.1):
        c = softmax(z/scale,axis=1).max(1)
        for count in (5,10,20):
            bins=np.clip(np.ceil(c*count).astype(int)-1,0,count-1)
            ece=sum(abs((c[bins==b] - correct[bins==b]).sum()) for b in range(count))/len(y)
            print('ECE',scale,count,ece)

if __name__=='__main__':
    fixed_budget()
    shifted_test()
    main(Path.cwd())
