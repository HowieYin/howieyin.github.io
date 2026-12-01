"""Real digits experiment: hard-label student versus temperature distillation.

Run: python3 experiment.py --out results
Requires numpy, scikit-learn, torch. CPU-only; no latency claims.
"""
import argparse
import copy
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


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 10))

    def forward(self, x):
        return self.net(x)


def metric(y, logits):
    pred = logits.argmax(1)
    cm = confusion_matrix(y.numpy(), pred.numpy(), labels=np.arange(10))
    per_class = []
    for c in range(10):
        tp = int(cm[c, c]); fn = int(cm[c].sum()-tp)
        fp = int(cm[:, c].sum()-tp); tn = int(cm.sum()-tp-fn-fp)
        precision = tp/max(tp+fp, 1); recall = tp/max(tp+fn, 1)
        per_class.append(dict(label=c, TP=tp, FP=fp, TN=tn, FN=fn,
                              precision=precision, recall=recall,
                              f1=2*precision*recall/max(precision+recall, 1e-30)))
    return dict(correct=int((pred == y).sum()), total=len(y),
                accuracy=float((pred == y).float().mean()),
                macro_precision=float(np.mean([r["precision"] for r in per_class])),
                macro_recall=float(np.mean([r["recall"] for r in per_class])),
                macro_f1=float(np.mean([r["f1"] for r in per_class])),
                confusion_matrix=cm.tolist(), per_class=per_class)


def train_model(model, x, y, ids, seed, epochs, teacher_logits=None, temperature=4.0,
                alpha=0.8):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(ids))
        total = 0.0
        for batch in perm.split(64):
            idx = ids[batch.numpy()]
            logits = model(x[idx])
            hard = nn.functional.cross_entropy(logits, y[idx])
            if teacher_logits is None:
                loss = hard
            else:
                soft = nn.functional.kl_div(
                    nn.functional.log_softmax(logits/temperature, dim=1),
                    nn.functional.softmax(teacher_logits[idx]/temperature, dim=1),
                    reduction="batchmean") * temperature**2
                loss = alpha*soft + (1-alpha)*hard
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(idx)
        history.append(total/len(ids))
    return history


def run(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_digits()
    raw = data.images.astype(np.float32)
    x = torch.tensor(raw[:, None]/16)
    y = torch.tensor(data.target, dtype=torch.long)
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                   random_state=42, stratify=data.target)
    xt, yt = x[test], y[test]
    teacher = Teacher()
    teacher_history = train_model(teacher, x, y, train, 17, 60)
    teacher.eval()
    with torch.no_grad():
        train_teacher_logits = teacher(x)
        teacher_test_logits = teacher(xt)
    teacher_metric = metric(yt, teacher_test_logits)
    seeds = [7, 19, 31]
    students = {}
    sweep = {}
    rows = []
    for seed in seeds:
        hard = Student()
        hard_history = train_model(hard, x, y, train, seed, 60)
        hard.eval()
        with torch.no_grad():
            hard_logits = hard(xt)
        students.setdefault(str(seed), {})["hard"] = metric(yt, hard_logits)
        students[str(seed)]["hard"]["params"] = sum(p.numel() for p in hard.parameters())
        students[str(seed)]["hard"]["history"] = hard_history
        distill = Student()
        distill_history = train_model(distill, x, y, train, seed, 60,
                                      train_teacher_logits, temperature=4.0, alpha=0.8)
        distill.eval()
        with torch.no_grad():
            distill_logits = distill(xt)
        students[str(seed)]["distill"] = metric(yt, distill_logits)
        students[str(seed)]["distill"]["params"] = sum(p.numel() for p in distill.parameters())
        students[str(seed)]["distill"]["history"] = distill_history
        for kind in ("hard", "distill"):
            r = students[str(seed)][kind]
            rows.append(dict(seed=seed, model=kind, accuracy=r["accuracy"],
                             macro_f1=r["macro_f1"], correct=r["correct"]))
    # Temperature sweep on one fixed student seed, preserving the same teacher and data.
    for temperature in [1.0, 2.0, 4.0, 8.0]:
        model = Student()
        history = train_model(model, x, y, train, 7, 60, train_teacher_logits,
                              temperature=temperature, alpha=0.8)
        model.eval()
        with torch.no_grad():
            logits = model(xt)
        sweep[str(temperature)] = dict(metric=metric(yt, logits), history=history)
    # Soft targets encode teacher's relative alternatives, not only its argmax.
    with torch.no_grad():
        t_prob = nn.functional.softmax(train_teacher_logits/4, dim=1)
        top2 = torch.topk(t_prob, 2, dim=1).values
        teacher_alt = dict(mean_top2_ratio=float((top2[:, 1]/top2[:, 0]).mean()),
                           mean_entropy=float((-t_prob*t_prob.clamp_min(1e-12).log()).sum(1).mean()),
                           teacher_train_accuracy=float((train_teacher_logits[train].argmax(1)==y[train]).float().mean()))
    torch.save(teacher.state_dict(), out/"teacher.pt")
    result = dict(
        config=dict(seeds=seeds, teacher_seed=17, epochs=60, batch_size=64, lr=0.003,
                    temperature=4.0, alpha=0.8, split_seed=42, train=len(train), test=len(test),
                    dataset="sklearn load_digits; 8x8; raw/16",
                    input_sha256=hashlib.sha256(raw.tobytes()+data.target.tobytes()).hexdigest(),
                    torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                    python=platform.python_version(), device="CPU", threads=1),
        teacher=teacher_metric, teacher_params=sum(p.numel() for p in teacher.parameters()),
        teacher_train=teacher_alt, students=students, temperature_sweep=sweep,
        curves=rows, split=dict(train=train.tolist(), test=test.tolist()))
    (out/"results.json").write_text(json.dumps(result, indent=2))
    print("teacher", teacher_metric["correct"], "/450", flush=True)
    for seed in seeds:
        print(seed, "hard", students[str(seed)]["hard"]["correct"],
              "distill", students[str(seed)]["distill"]["correct"], flush=True)
    print("temperature", {k:v["metric"]["correct"] for k,v in sweep.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.out)
