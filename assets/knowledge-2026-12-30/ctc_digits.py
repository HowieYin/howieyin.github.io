"""CPU CTC recognizer trained only on two-character transcripts, no frame targets."""
from itertools import groupby
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def make_pairs(images, labels, pool, n, seed):
    rng = np.random.default_rng(seed)
    by_digit = [pool[labels[pool] == d] for d in range(10)]
    x = np.zeros((n, 8, 24), dtype=np.float32)
    targets = []
    for i in range(n):
        a = rng.integers(10)
        b = a if i % 2 == 0 else (a + rng.integers(1, 10)) % 10
        start = rng.integers(4)
        second = start + 8 + rng.integers(5)
        x[i, :, start:start+8] = images[rng.choice(by_digit[a])] / 16
        x[i, :, second:second+8] = images[rng.choice(by_digit[b])] / 16
        targets.append([a+1, b+1])
    return torch.tensor(x), torch.tensor(targets)

def decoded(row):
    return [k for k,_ in groupby(row) if k != 0]

def run():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    data = load_digits()
    train, test = train_test_split(np.arange(len(data.target)), stratify=data.target,
                                   random_state=7, test_size=.25)
    x,y = make_pairs(data.images,data.target,train,4000,11)
    xt,yt = make_pairs(data.images,data.target,test,800,13)
    model = nn.Sequential(nn.Conv1d(8,48,5,padding=2),nn.ReLU(),
                          nn.Conv1d(48,48,5,padding=2),nn.ReLU(),nn.Conv1d(48,11,1))
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    loss_fn = nn.CTCLoss(blank=0)
    for epoch in range(20):
        for ix in torch.randperm(len(y)).split(64):
            lp = model(x[ix]).log_softmax(1).permute(2,0,1)
            n = len(ix)
            loss = loss_fn(lp,y[ix],torch.full((n,),lp.shape[0]),torch.full((n,),2))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        probs = model(xt).softmax(1).numpy()
    preds = [decoded(r) for r in probs.argmax(1).tolist()]
    ok = np.array([p == t for p,t in zip(preds,yt.tolist())])
    repeat = (yt[:,0]==yt[:,1]).numpy()
    print("Exact / repeat / distinct",ok.sum(),ok[repeat].sum(),ok[~repeat].sum())
    for mask in [repeat & ok, ~ok]:
        i = np.flatnonzero(mask)[0]
        print("Sample",i,"target",yt[i].tolist(),"prediction",preds[i],"frame IDs",probs[i].argmax(0))
    return xt.numpy(),yt.numpy(),probs,ok

def plot_examples(x, y, probs, ok):
    import matplotlib.pyplot as plt
    from ctc import forward
    fig, axes = plt.subplots(2,2,figsize=(10,5),layout='constrained',
                             gridspec_kw={'height_ratios':[1,1.7]})
    for col,mask in enumerate(((y[:,0]==y[:,1]) & ok, ~ok)):
        i=np.flatnonzero(mask)[0]
        ids=probs[i].argmax(0).tolist()
        target=''.join(str(k-1) for k in y[i])
        pred=''.join(str(k-1) for k in decoded(ids))
        frames=[dict(zip(['_']+list('0123456789'),p)) for p in probs[i].T]
        print('Transcript masses',i,target,forward(frames,target),pred,forward(frames,pred))
        axes[0,col].imshow(x[i],cmap='gray',interpolation='nearest',vmin=0,vmax=1)
        axes[0,col].set_title(f'Sample {i}: label {target} / greedy {pred}')
        axes[0,col].axis('off')
        axes[1,col].imshow(probs[i],cmap='Blues',interpolation='nearest',
                           aspect='auto',vmin=0,vmax=1)
        axes[1,col].set_yticks(range(11),['blank']+list('0123456789'))
        axes[1,col].set_xlabel('Output frame (0–23)')
    fig.savefig('ctc-frame-scores.png',dpi=150)
    plt.close(fig)

if __name__ == '__main__':
    plot_examples(*run())
