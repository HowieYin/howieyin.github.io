"""Independent contracts for the experiment's interventions and measurements."""
import numpy as np
import torch
from experiment import shift_zero, cue, binary_counts, operator

x = torch.zeros(2, 1, 16, 16)
x[:, :, 4:12, 4:12] = torch.arange(64).reshape(8, 8) / 64
y = np.array([0, 1])
moved = shift_zero(x, 1, 0)
assert torch.equal(moved[:, :, 5:13, 4:12], x[:, :, 4:12, 4:12])
assert moved[:, :, 0].count_nonzero() == 0
for kind in ["aligned", "reversed", "random", "absent"]:
    intervention = cue(x, y, kind)
    assert torch.equal(intervention[:, :, 4:12, 4:12], x[:, :, 4:12, 4:12])
assert torch.equal(cue(x, y, "aligned")[:, :, :4, :4],
                   cue(x, 1-y, "reversed")[:, :, :4, :4])
assert cue(x, y, "cue-only")[:, :, 4:12, 4:12].count_nonzero() == 0
m = binary_counts(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
assert [m[k] for k in ["TP", "FP", "TN", "FN"]] == [1, 1, 1, 1]
assert m["Accuracy"] == m["Precision"] == m["Recall"] == m["F1"] == .5
a = torch.arange(128, dtype=torch.float32).reshape(2, 1, 8, 8)
for blur in [False, True]:
    full = operator(a, blur, 1)
    assert torch.allclose(operator(torch.roll(a, 1, -1), blur, 1),
                          torch.roll(full, 1, -1), atol=1e-5)
    down = operator(a, blur, 2)
    assert torch.allclose(operator(torch.roll(a, 2, -1), blur, 2),
                          torch.roll(down, 1, -1), atol=1e-5)
print("PASS: pixel preservation, cue counterfactual, confusion counts, equivariance")
