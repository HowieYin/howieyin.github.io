"""Compare greedy decoding with a prefix beam on the same saved-in-memory scores."""
from collections import defaultdict
import numpy as np
from ctc_digits import run, decoded

def prefix_beam(frames, width):
    # Each prefix stores mass ending in blank, then mass ending in a label.
    beam = {(): (1., 0.)}
    for frame in frames:
        candidates = defaultdict(lambda: [0., 0.])
        for prefix, (blank, label) in beam.items():
            total = blank + label
            candidates[prefix][0] += total * frame[0]
            for k, emission in enumerate(frame[1:], start=1):
                if prefix and k == prefix[-1]:
                    candidates[prefix][1] += label * emission
                    candidates[prefix + (k,)][1] += blank * emission
                else:
                    candidates[prefix + (k,)][1] += total * emission
        beam = dict(sorted(candidates.items(),key=lambda item: -sum(item[1]))[:width])
    return list(next(iter(beam)))

if __name__ == '__main__':
    from itertools import product
    small = [[.5,.3,.2],[.2,.5,.3],[.4,.2,.4]]
    exact = defaultdict(float)
    for path in product(range(3), repeat=3):
        exact[tuple(decoded(path))] += np.prod([p[k] for p,k in zip(small,path)])
    assert prefix_beam(small,27) == list(max(exact,key=exact.get))
    _,y,probs,greedy_ok = run()
    for width in (1,4,12):
        pred = [prefix_beam(p.T.astype(float).tolist(),width) for p in probs]
        ok = np.array([v == t for v,t in zip(pred,y.tolist())])
        print('beam, exact, rescues, regressions',width,ok.sum(),
              (ok & ~greedy_ok).sum(), (~ok & greedy_ok).sum(),flush=True)
