#!/usr/bin/env python3
"""Two real-data experiments. Run with --output DIR; no GPU or network needed."""
import argparse
import copy
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import sklearn
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import torch
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=Path("results"))
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False})
colors = ["#386cb0", "#f08c46", "#56a66c", "#ca5362", "#8b6eb0",
          "#a66a43", "#cd76ad", "#707b88", "#ad9a36", "#38a4af"]


def dump(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def table(name, rows):
    assert rows
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(name, fig):
    fig.savefig(out / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# The provided dataset can be used offline without relying on sklearn's copy.
data_path = Path(__file__).with_name("digits.npz")
if data_path.exists():
    data = np.load(data_path)
    raw, y = data["raw"], data["labels"]
else:
    data = load_digits()
    raw, y = data.data.astype(np.float64), data.target.astype(np.int64)
assert raw.shape == (1797, 64) and set(y) == set(range(10))
assert raw.min() == 0 and raw.max() == 16
X = raw / 16
np.savez_compressed(out / "digits.npz", raw=raw, labels=y)
data_hash = hashlib.sha256(raw.tobytes() + y.tobytes()).hexdigest()
train, test = train_test_split(np.arange(len(y)), test_size=450,
                               stratify=y, random_state=20261207)
np.savez_compressed(out / "split.npz", train=train, test=test)
dump("environment.json", {
    "python": sys.version, "platform": platform.platform(),
    "numpy": np.__version__, "torch": torch.__version__,
    "scipy": scipy.__version__, "sklearn": sklearn.__version__,
    "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
    "dataset_sha256_raw_float64_then_labels_int64": data_hash,
    "shape": list(X.shape), "device": "CPU", "torch_threads": 1,
    "adam": {"seeds": [7, 19, 31], "decays": [0, .001, .01, .1],
             "lr": .001, "epochs": 40, "batch_size": 64,
             "betas": [.9, .999], "eps": 1e-8,
             "decay_bias": False, "split_random_state": 20261207},
    "tsne": {"perplexities": [5, 30, 100], "seeds": [7, 19, 31],
             "max_iter": 1000, "metric": "euclidean",
             "early_exaggeration": 12, "learning_rate": "auto",
             "angle": .5, "method": "barnes_hut", "n_jobs": 1}
})


def model():
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))


def class_metrics(cm):
    n = int(cm.sum())
    result = []
    for c in range(10):
        tp = int(cm[c, c])
        fn = int(cm[c].sum()) - tp
        fp = int(cm[:, c].sum()) - tp
        tn = n - tp - fn - fp
        precision = tp / (tp + fp) if tp + fp else 0.
        recall = tp / (tp + fn) if tp + fn else 0.
        result.append(dict(label=c, TP=tp, FP=fp, TN=tn, FN=fn,
                           accuracy=(tp + tn)/n, precision=precision,
                           recall=recall,
                           f1=2*precision*recall/(precision+recall)
                           if precision+recall else 0.))
    assert sum(r["TP"] for r in result) == np.trace(cm)
    assert all(r["TP"] + r["FP"] + r["TN"] + r["FN"] == n for r in result)
    return result


def verify_step(net, opt, mode, seed, wd):
    """Independent hand update on real trained parameters, gradient and state."""
    errors = []
    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            g = p.grad.clone()
            b1, b2 = group["betas"]
            lr, decay, eps = group["lr"], group["weight_decay"], group["eps"]
            t = int(state["step"]) + 1
            if mode == "Adam":
                g = g + decay * p.detach()
                base = p.detach()
            else:
                base = p.detach() * (1 - lr * decay)
            m = b1*state["exp_avg"] + (1-b1)*g
            v = b2*state["exp_avg_sq"] + (1-b2)*g.square()
            expected = base - lr*(m/(1-b1**t))/(torch.sqrt(v/(1-b2**t))+eps)
            q = nn.Parameter(p.detach().clone())
            q.grad = p.grad.clone()
            cls = torch.optim.Adam if mode == "Adam" else torch.optim.AdamW
            one = cls([q], lr=lr, weight_decay=decay, betas=(b1,b2),
                      eps=eps, foreach=False, fused=False)
            one.state[q] = copy.deepcopy(state)
            one.step()
            errors.append(float((q.detach()-expected).abs().max()))
    error = max(errors)
    assert error < 1e-6, (mode, error)
    return dict(mode=mode, seed=seed, weight_decay=wd, max_abs_error=error)


xt = torch.tensor(X[train], dtype=torch.float32)
yt = torch.tensor(y[train], dtype=torch.long)
xe = torch.tensor(X[test], dtype=torch.float32)
ye = torch.tensor(y[test], dtype=torch.long)
history, runs, by_class, checks, predictions = [], [], [], [], []
zero_decay_states = {}
total = 24
done = 0
started = time.perf_counter()
for seed in [7, 19, 31]:
    torch.manual_seed(seed)
    initial = model().state_dict()
    orders = [np.random.default_rng(seed*1000+epoch).permutation(len(train))
              for epoch in range(40)]
    for wd in [0, .001, .01, .1]:
        for mode in ["Adam", "AdamW"]:
            net = model()
            net.load_state_dict(initial)
            weights = [p for name, p in net.named_parameters() if "weight" in name]
            biases = [p for name, p in net.named_parameters() if "bias" in name]
            cls = torch.optim.Adam if mode == "Adam" else torch.optim.AdamW
            opt = cls([{"params": weights, "weight_decay": wd},
                       {"params": biases, "weight_decay": 0}],
                      lr=.001, betas=(.9, .999), eps=1e-8,
                      foreach=False, fused=False)
            for epoch, order in enumerate(orders, 1):
                net.train()
                for offset in range(0, len(order), 64):
                    batch = order[offset:offset+64]
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(net(xt[batch]), yt[batch])
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    train_loss = float(nn.functional.cross_entropy(net(xt), yt))
                    logits = net(xe)
                    test_loss = float(nn.functional.cross_entropy(logits, ye))
                    pred = logits.argmax(1).numpy()
                    norm = float(torch.sqrt(sum(p.square().sum() for p in weights)))
                history.append(dict(mode=mode, seed=seed, weight_decay=wd,
                                    epoch=epoch, train_ce=train_loss, test_ce=test_loss,
                                    test_accuracy=float(np.mean(pred == y[test])),
                                    weight_l2_norm=norm))
            cm = confusion_matrix(y[test], pred, labels=np.arange(10))
            metrics = class_metrics(cm)
            runs.append(dict(mode=mode, seed=seed, weight_decay=wd,
                             train_ce=train_loss, test_ce=test_loss,
                             accuracy=float(np.mean(pred == y[test])),
                             precision_macro=float(np.mean([m["precision"] for m in metrics])),
                             recall_macro=float(np.mean([m["recall"] for m in metrics])),
                             f1_macro=float(np.mean([m["f1"] for m in metrics])),
                             weight_l2_norm=norm, correct=int(np.trace(cm)), n=450))
            by_class.extend(dict(mode=mode, seed=seed, weight_decay=wd, **m) for m in metrics)
            predictions.extend(dict(mode=mode, seed=seed, weight_decay=wd,
                                    sample_id=int(i), label=int(label), prediction=int(p))
                               for i, label, p in zip(test, y[test], pred))
            # Recompute actual batch gradient at final parameters, no evaluation contamination.
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(xt[orders[-1][:64]]),
                                        yt[orders[-1][:64]]).backward()
            checks.append(verify_step(net, opt, mode, seed, wd))
            if wd == 0:
                state = {k: v.clone() for k, v in net.state_dict().items()}
                if mode == "Adam":
                    zero_decay_states[seed] = state
                else:
                    assert all(torch.equal(state[k], zero_decay_states[seed][k]) for k in state)
            if seed == 7 and wd == .01 and mode == "AdamW":
                real = weights[0].detach().flatten()[:32].clone()
            done += 1
            print(f"Adam experiment {done}/{total} ({done/total:.0%}) "
                  f"{mode} seed={seed} wd={wd} accuracy={runs[-1]['accuracy']:.4f}",
                  flush=True)

table("adam_history.csv", history)
table("adam_runs.csv", runs)
table("adam_class_metrics.csv", by_class)
table("adam_predictions.csv", predictions)
dump("adam_step_checks.json", checks)
none_zero = []
for mode in ["Adam", "AdamW"]:
    for kind in ["None", "zero"]:
        p = nn.Parameter(real.clone())
        p.grad = None if kind == "None" else torch.zeros_like(p)
        cls = torch.optim.Adam if mode == "Adam" else torch.optim.AdamW
        opt = cls([p], lr=.001, weight_decay=.01, foreach=False, fused=False)
        opt.step()
        delta = float((p.detach()-real).abs().max())
        if kind == "None":
            assert delta == 0 and len(opt.state) == 0
        elif mode == "AdamW":
            assert torch.allclose(p.detach(), real*(1-.001*.01), atol=0, rtol=0)
        none_zero.append(dict(mode=mode, gradient=kind,
                              max_abs_delta=delta, state_created=bool(opt.state)))
dump("adam_none_zero.json", none_zero)
df = pd.DataFrame(runs)
summary = df.groupby(["mode", "weight_decay"]).agg(
    accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
    train_ce_mean=("train_ce", "mean"), test_ce_mean=("test_ce", "mean"),
    norm_mean=("weight_l2_norm", "mean"), macro_f1_mean=("f1_macro", "mean"))
summary.to_csv(out / "adam_summary.csv")
fig, ax = plt.subplots(1, 3, figsize=(11.4, 3.6), layout="constrained")
for mode, color in [("Adam", colors[0]), ("AdamW", colors[1])]:
    rows = summary.loc[mode]
    axis = np.arange(4)
    ax[0].errorbar(axis, rows.accuracy_mean*100, yerr=rows.accuracy_std*100,
                   marker="o", capsize=4, label=mode, color=color)
    ax[1].plot(axis, rows.norm_mean, "o-", label=mode, color=color)
    ax[2].plot(axis, rows.train_ce_mean, "o-", label=mode, color=color)
for a, title, ylabel in zip(ax, ["Test accuracy", "Weight magnitude", "Pure task loss"],
                            ["Accuracy (%) / mean ± sample SD", "L2 norm / weights only",
                             "Training cross entropy"]):
    a.set(title=title, ylabel=ylabel, xlabel="weight_decay")
    a.set_xticks(np.arange(4), ["0", "0.001", "0.01", "0.1"])
    a.grid(alpha=.18)
ax[0].legend()
figure("adam-sweep.svg", fig)
fig, ax = plt.subplots(figsize=(7.5, 3.2), layout="constrained")
h = pd.DataFrame(history)
for mode, color in [("Adam", colors[0]), ("AdamW", colors[1])]:
    for wd, style in [(.01, "-"), (.1, "--")]:
        r = h[(h["mode"] == mode) & (h["weight_decay"] == wd)]
        r = r.groupby("epoch").weight_l2_norm.mean()
        ax.plot(r.index, r.values, style, color=color, label=f"{mode} decay={wd}")
ax.set(xlabel="Epoch", ylabel="Weight L2 norm (3 seeds mean)", title="Same coefficient, different regularization trajectory")
ax.legend(ncol=2, fontsize=9)
figure("adam-norm-history.svg", fig)

print(f"Training complete in {time.perf_counter()-started:.1f}s", flush=True)
dist_high = pdist(X)
matrix_high = squareform(dist_high)
np.fill_diagonal(matrix_high, np.inf)
neighbors_high = np.argsort(matrix_high, axis=1, kind="stable")[:, :10]
centroids_high = np.stack([X[y == c].mean(0) for c in range(10)])
center_high = squareform(pdist(centroids_high))
pair_rows, radius_rows, embeddings, tsne_rows = [], [], {}, []


def measure(name, emb, perplexity, seed, init, kl=None, seconds=None, iters=None, lr=None):
    low_dist = pdist(emb)
    matrix_low = squareform(low_dist)
    np.fill_diagonal(matrix_low, np.inf)
    neighbors_low = np.argsort(matrix_low, axis=1, kind="stable")[:, :10]
    recall = np.mean([len(set(a) & set(b))/10 for a, b in zip(neighbors_high, neighbors_low)])
    centroids = np.stack([emb[y == c].mean(0) for c in range(10)])
    center_low = squareform(pdist(centroids))
    idx = np.triu_indices(10, 1)
    row = dict(name=name, perplexity=perplexity, seed=seed, init=init,
               recall_at_10=float(recall),
               trustworthiness_at_10=float(trustworthiness(X, emb, n_neighbors=10)),
               all_pairs_spearman=float(spearmanr(dist_high, low_dist).statistic),
               centroid_pairs_spearman=float(spearmanr(center_high[idx], center_low[idx]).statistic),
               kl=kl, seconds=seconds, iterations=iters, effective_learning_rate=lr)
    tsne_rows.append(row)
    embeddings[name] = emb
    np.save(out / f"{name}.npy", emb)
    ch, cl = center_high.copy(), center_low.copy()
    np.fill_diagonal(ch, np.inf)
    np.fill_diagonal(cl, np.inf)
    for c in range(10):
        radius_rows.append(dict(name=name, label=c,
            high_median_radius=float(np.median(np.linalg.norm(X[y == c]-centroids_high[c], axis=1))),
            low_median_radius=float(np.median(np.linalg.norm(emb[y == c]-centroids[c], axis=1))),
            high_nearest_centroid=int(np.argmin(ch[c])),
            low_nearest_centroid=int(np.argmin(cl[c]))))
    for a, b in zip(*idx):
        pair_rows.append(dict(name=name, label_a=int(a), label_b=int(b),
                              high_centroid_distance=float(center_high[a,b]),
                              low_centroid_distance=float(center_low[a,b])))
    print(f"Embedding {len(tsne_rows)}/11 {name}: recall@10={recall:.3f} "
          f"all-pair rho={row['all_pairs_spearman']:.3f}", flush=True)


pca = PCA(n_components=2, svd_solver="full")
measure("pca2", pca.fit_transform(X), None, None, "PCA")
dump("pca_variance.json", pca.explained_variance_ratio_.tolist())
for perp in [5, 30, 100]:
    for seed in [7, 19, 31]:
        start = time.perf_counter()
        tsne = TSNE(n_components=2, perplexity=perp, early_exaggeration=12,
                    learning_rate="auto", max_iter=1000,
                    init="random", random_state=seed, metric="euclidean",
                    method="barnes_hut", angle=.5, n_jobs=1)
        emb = tsne.fit_transform(X)
        measure(f"tsne-p{perp}-s{seed}", emb, perp, seed, "random",
                float(tsne.kl_divergence_), time.perf_counter()-start,
                int(tsne.n_iter_), float(tsne.learning_rate_))
start = time.perf_counter()
tsne = TSNE(perplexity=30, init="pca", random_state=7, max_iter=1000, n_jobs=1)
emb = tsne.fit_transform(X)
measure("tsne-p30-pca", emb, 30, 7, "pca", float(tsne.kl_divergence_),
        time.perf_counter()-start, int(tsne.n_iter_), float(tsne.learning_rate_))
table("embedding_metrics.csv", tsne_rows)
table("centroid_pairs.csv", pair_rows)
table("class_radii.csv", radius_rows)
fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), layout="constrained")
names = ["pca2", "tsne-p5-s7", "tsne-p30-s7",
         "tsne-p100-s7", "tsne-p30-s19", "tsne-p30-pca"]
for ax, name in zip(axes.flat, names):
    emb = embeddings[name]
    for c in range(10):
        ax.scatter(*emb[y == c].T, s=5, color=colors[c], alpha=.7, rasterized=False)
        center = emb[y == c].mean(0)
        ax.text(*center, str(c), ha="center", va="center", fontsize=11, weight="bold",
                bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor=colors[c], alpha=.9))
    row = next(r for r in tsne_rows if r["name"] == name)
    ax.set_title(f"{name}\nrecall@10={row['recall_at_10']:.3f}; global rho={row['all_pairs_spearman']:.3f}", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Same 1,797 images. Labels only color the result. Panel scales differ.", fontsize=12)
figure("tsne-maps.svg", fig)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
for perp, color in zip([5, 30, 100], colors[:3]):
    r = [x for x in tsne_rows if x["perplexity"] == perp and x["init"] == "random"]
    axes[0].scatter([x["recall_at_10"] for x in r], [x["all_pairs_spearman"] for x in r],
                    label=f"perplexity={perp}", color=color, s=45)
axes[0].scatter(tsne_rows[0]["recall_at_10"], tsne_rows[0]["all_pairs_spearman"],
                marker="x", s=60, color="#333333", label="PCA2")
axes[0].set(xlabel="Original top-10 neighbor recall", ylabel="All-pair distance Spearman",
            title="Local preservation and global geometry differ")
axes[0].legend(fontsize=8)
for name, color in [("tsne-p30-s7", colors[0]), ("tsne-p30-s19", colors[1])]:
    rows = [r for r in pair_rows if r["name"] == name]
    axes[1].scatter([r["high_centroid_distance"] for r in rows],
                    [r["low_centroid_distance"] for r in rows],
                    label=name, s=20, alpha=.7, color=color)
axes[1].set(xlabel="64D class centroid distance", ylabel="2D class centroid distance",
            title="45 class pairs; same perplexity, different seeds")
axes[1].legend(fontsize=8)
figure("tsne-metrics.svg", fig)
fig, axes = plt.subplots(2, 10, figsize=(10, 2.8), layout="constrained")
for c in range(10):
    ids = np.flatnonzero(y == c)[:2]
    for row, i in enumerate(ids):
        axes[row,c].imshow(raw[i].reshape(8,8), cmap="gray_r", vmin=0, vmax=16)
        axes[row,c].axis("off")
        axes[row,c].set_title(f"{c} / id {i}", fontsize=8)
fig.suptitle("Real digit inputs (first two examples per class)")
figure("digit-inputs.svg", fig)
print("Both experiments and figures complete.", flush=True)
