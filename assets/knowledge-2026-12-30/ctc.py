"""Enumerate all alignments and independently verify the CTC forward recurrence."""
from collections import defaultdict
from itertools import groupby, product
from math import isclose, prod

blank = "_"


def collapse(path):
    return "".join(k for k, _ in groupby(path) if k != blank)


def forward(frames, target):
    states = [blank]
    for token in target:
        states.extend([token, blank])
    prev = [1.0] + [0.0] * (len(states) - 1)
    for frame in frames:
        cur = []
        for s, token in enumerate(states):
            mass = prev[s]
            if s >= 1:
                mass += prev[s - 1]
            if s >= 2 and token != blank and token != states[s - 2]:
                mass += prev[s - 2]
            cur.append(mass * frame[token])
        prev = cur
    return sum(prev[-2:])


if __name__ == "__main__":
    for frames in ([{blank: .6, "A": .4}] * 2,
                   [{blank: .5, "A": .3, "B": .2},
                    {blank: .2, "A": .5, "B": .3},
                    {blank: .4, "A": .2, "B": .4}]):
        totals = defaultdict(float)
        for path in product(*(f.keys() for f in frames)):
            totals[collapse(path)] += prod(f[c] for f, c in zip(frames, path))
        assert isclose(sum(totals.values()), 1.0)
        for target, prob in totals.items():
            assert isclose(forward(frames, target), prob)
        assert forward(frames, "A" * len(frames)) == 0
        print(dict(totals))
