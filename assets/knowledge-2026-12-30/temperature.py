"""Fit a single temperature on held-out digits, then score untouched test data."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def scores(logits, labels, temperature):
    lp = log_softmax(logits / temperature, axis=1)
    pred = lp.argmax(axis=1)
    confidence = np.exp(lp.max(axis=1))
    correct = pred == labels
    # Right-closed equal-width bins, clamping the two endpoints.
    bins = np.clip(np.ceil(confidence * 10).astype(int) - 1, 0, 9)
    ece = sum(abs((confidence[bins == b] - correct[bins == b]).sum())
              for b in range(10)) / len(labels)
    accept = confidence >= .95
    return (int(correct.sum()), confidence.mean(), -lp[np.arange(len(labels)), labels].mean(),
            ece, int(accept.sum()), int((accept & ~correct).sum()))


def digit_split(seed):
    x, y = load_digits(return_X_y=True)
    train, rest = train_test_split(np.arange(len(y)), test_size=.4, stratify=y, random_state=seed)
    cal, test = train_test_split(rest, test_size=.5, stratify=y[rest], random_state=seed)
    return x, y, train, cal, test


def fit_classifier(x, y, train):
    model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000).fit(x[train] / 16, y[train])
    return model


def split_logits(seed):
    x, y, train, cal, test = digit_split(seed)
    model = fit_classifier(x, y, train)
    zcal, ztest = (model.decision_function(x[i] / 16) for i in (cal, test))
    return zcal, y[cal], ztest, y[test]


def run(seed):
    zcal, ycal, ztest, ytest = split_logits(seed)
    opt = minimize_scalar(lambda log_t: scores(zcal, ycal, np.exp(log_t))[2],
                          method="bounded", bounds=(-4, 4))
    assert opt.success
    temp = np.exp(opt.x)
    assert np.array_equal(ztest.argmax(1), (ztest / temp).argmax(1))
    return temp, [scores(ztest, ytest, t) for t in (1, temp, .1)]


if __name__ == "__main__":
    for seed in (7, 19, 31):
        t, rows = run(seed)
        print(seed, f"T={t:.5f}", rows)
