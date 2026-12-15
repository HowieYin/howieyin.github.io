"""CPU experiments. With data.npz beside this file, no dataset download is used."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
import sklearn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parent
SEEDS = [7, 19, 31]
SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
KERNEL = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16


def shift_zero(x, dy, dx):
    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    out[..., max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)] = \
        x[..., max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
    return out


def cue(x, labels, kind):
    out = x.clone()
    labels = np.asarray(labels)
    if kind == "absent":
        return out
    bits = labels if kind in ["aligned", "cue-only"] else (
        1-labels if kind == "reversed" else
        np.random.default_rng(20261215).integers(0, 2, len(labels)))
    if kind == "cue-only":
        out.zero_()
    out[..., :4, :4] = torch.tensor(.25 + .75*bits, dtype=x.dtype)[:, None, None, None]
    return out


def binary_counts(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    p, r = tp/max(1, tp+fp), tp/max(1, tp+fn)
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, Accuracy=(tp+tn)/len(y),
                Precision=p, Recall=r, F1=2*p*r/(p+r) if p+r else 0.)


def operator(x, blur=False, stride=2):
    sobel = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])[None, None]/8
    z = F.relu(F.conv2d(F.pad(x, (1, 1, 1, 1), mode="circular"), sobel))
    if blur:
        z = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="circular"), KERNEL[None, None])
    return z[..., ::stride, ::stride]


class CNN(nn.Module):
    def __init__(self, blur=False, classes=10):
        super().__init__()
        self.blur = blur
        self.conv1 = nn.Conv2d(1, 16, 3, stride=1 if blur else 2, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, stride=1 if blur else 2, padding=1)
        self.fc = nn.Linear(32*4*4, classes)
        self.register_buffer("kernel", KERNEL[None, None])

    def block(self, x, conv):
        x = F.relu(conv(x))
        if self.blur:
            c = x.shape[1]
            x = F.conv2d(x, self.kernel.expand(c, 1, 3, 3), stride=2, padding=1, groups=c)
        return x

    def forward(self, x):
        return self.fc(self.block(self.block(x, self.conv1), self.conv2).flatten(1))


def load_data():
    path = ROOT / "data.npz"
    if not path.exists():
        from sklearn.datasets import load_digits
        from sklearn.model_selection import train_test_split
        digits = load_digits()
        ids = np.arange(len(digits.target))
        train, test = train_test_split(ids, test_size=450, random_state=20261215,
                                      stratify=digits.target)
        np.savez_compressed(path, images=digits.images.astype(np.float32),
                            labels=digits.target, train_ids=train, test_ids=test)
    data = np.load(path)
    canvas = torch.zeros(len(data["labels"]), 1, 16, 16)
    canvas[:, 0, 4:12, 4:12] = torch.tensor(data["images"])/16
    return data, canvas


def fit(x, y, train_ids, seed, mode, classes, epochs):
    torch.manual_seed(seed)
    net = CNN(blur=mode == "blur", classes=classes)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    order_rng = np.random.default_rng(seed)
    aug_rng = np.random.default_rng(seed+1000)
    target = torch.tensor(y, dtype=torch.long)
    curves = []
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        losses = []
        for ids in np.array_split(order_rng.permutation(train_ids), 22):
            batch = x[ids]
            if mode == "augmented":
                dy, dx = aug_rng.integers(-1, 2, 2)
                batch = shift_zero(batch, int(dy), int(dx))
            opt.zero_grad()
            loss = F.cross_entropy(net(batch), target[ids])
            loss.backward()
            opt.step()
            losses.append(loss.item())
        curves.append(dict(epoch=epoch+1, loss=float(np.mean(losses))))
    net.eval()
    return net, curves, time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, canvas = load_data()
    y = data["labels"]
    train, test = data["train_ids"], data["test_ids"]
    assert len(train) == 1347 and len(test) == 450
    assert not set(train) & set(test)
    # Circular-boundary operator identities are separate from zero-canvas CNN evaluations.
    small = torch.tensor(data["images"])[:, None]/16
    op = []
    for blur in [False, True]:
        dense, down = operator(small, blur, 1), operator(small, blur, 2)
        one = operator(torch.roll(small, 1, -1), blur, 2)
        even_error = float((operator(torch.roll(small, 2, -1), blur, 2)-torch.roll(down, 1, -1)).abs().max())
        dense_error = float((operator(torch.roll(small, 1, -1), blur, 1)-torch.roll(dense, 1, -1)).abs().max())
        assert even_error < 1e-6 and dense_error < 1e-6
        phase = (one-down).abs().flatten(1).mean(1).numpy()
        for i, value in enumerate(phase):
            op.append(dict(sample_id=i, mode="blur" if blur else "plain", phase_mae=float(value),
                           even_max=even_error, dense_max=dense_error))
    pd.DataFrame(op).to_csv(out/"operator.csv", index=False)
    a_rows, a_preds, b_rows, b_preds, history, times = [], [], [], [], [], []
    completed = 0
    for seed in SEEDS:
        for mode in ["plain", "blur", "augmented"]:
            net, curves, seconds = fit(canvas, y, train, seed, mode, 10, args.epochs)
            preds = []
            for dy, dx in SHIFTS:
                with torch.no_grad():
                    prob = net(shift_zero(canvas[test], dy, dx)).softmax(1).numpy()
                pred = prob.argmax(1)
                preds.append(pred)
                for sid, target, prediction, confidence in zip(test, y[test], pred, prob.max(1)):
                    a_preds.append(dict(seed=seed, mode=mode, dy=dy, dx=dx,
                                        sample_id=int(sid), label=int(target),
                                        pred=int(prediction), confidence=float(confidence)))
            preds = np.stack(preds)
            a_rows.append(dict(seed=seed, mode=mode, clean_accuracy=float((preds[0]==y[test]).mean()),
                               shifted_accuracy=float((preds[1:]==y[test]).mean()),
                               consistency=float((preds[1:]==preds[0]).mean()),
                               joint_correct=float(np.all(preds==y[test], axis=0).mean()),
                               parameters=sum(p.numel() for p in net.parameters()),
                               train_seconds=seconds))
            torch.save(net.state_dict(), out/f"a-{mode}-{seed}.pt")
            history.extend(dict(track="a", mode=mode, seed=seed, **r) for r in curves)
            times.append(seconds)
            completed += 1
            print(f"{completed}/15 ({completed/15:.0%}) A {seed} {mode}: {a_rows[-1]}", flush=True)
        parity = y % 2
        for mode in ["clean-trained", "cue-trained"]:
            xtrain = cue(canvas, parity, "aligned") if mode == "cue-trained" else canvas
            net, curves, seconds = fit(xtrain, parity, train, seed, "plain", 2, args.epochs)
            for kind in ["absent", "aligned", "reversed", "random", "cue-only"]:
                altered = cue(canvas[test], parity[test], kind)
                if kind != "cue-only":
                    assert torch.equal(altered[:, :, 4:12, 4:12], canvas[test, :, 4:12, 4:12])
                with torch.no_grad():
                    score = net(altered).softmax(1)[:, 1].numpy()
                pred = (score >= .5).astype(int)
                metrics = binary_counts(parity[test], pred)
                expected = [accuracy_score(parity[test], pred),
                            precision_score(parity[test], pred, zero_division=0),
                            recall_score(parity[test], pred, zero_division=0),
                            f1_score(parity[test], pred, zero_division=0)]
                assert np.allclose([metrics[k] for k in ["Accuracy", "Precision", "Recall", "F1"]], expected)
                b_rows.append(dict(seed=seed, mode=mode, condition=kind, **metrics))
                for sid, target, prediction, value in zip(test, parity[test], pred, score):
                    b_preds.append(dict(seed=seed, mode=mode, condition=kind,
                                        sample_id=int(sid), label=int(target), pred=int(prediction),
                                        odd_score=float(value)))
            torch.save(net.state_dict(), out/f"b-{mode}-{seed}.pt")
            history.extend(dict(track="b", mode=mode, seed=seed, **r) for r in curves)
            times.append(seconds)
            completed += 1
            print(f"{completed}/15 ({completed/15:.0%}) B {seed} {mode}: "+
                  str([r for r in b_rows if r["seed"]==seed and r["mode"]==mode]), flush=True)
    for filename, rows in [("a_summary.csv", a_rows), ("a_predictions.csv", a_preds),
                            ("b_metrics.csv", b_rows), ("b_predictions.csv", b_preds),
                            ("training.csv", history)]:
        pd.DataFrame(rows).to_csv(out/filename, index=False)
    versions = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    sklearn=sklearn.__version__, pandas=pd.__version__)
    meta = dict(versions=versions, device="CPU", platform=platform.platform(),
                seeds=SEEDS, epochs=args.epochs, optimizer="Adam", lr=.001, train=1347, test=450,
                train_seconds_total=sum(times), threads=1, positive_label="odd digit",
                threshold=.5, dataset="sklearn load_digits, raw pixel range 0..16",
                data_sha256=hashlib.sha256((ROOT/"data.npz").read_bytes()).hexdigest())
    (out/"metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
