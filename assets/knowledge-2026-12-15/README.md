# Anti-aliasing and shortcut-learning experiments

These are controlled CPU teaching experiments, not a reproduction of the papers' ImageNet results.
Python 3.12.2, single CPU thread, three paired seeds 7/19/31, Adam lr=0.001, 40 epochs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_contracts.py
python experiment.py --out results
python plots.py
```

data.npz contains all 1797 original sklearn digits images (raw range 0..16), labels and the
fixed 1347/450 train/test sample IDs. It is loaded locally; no dataset network access is used.
Recorded package versions are exact observed versions; use compatible available versions if
those packages are unavailable for your platform, and record any metric changes.

Track A: 16×16 zero canvas, original 8×8 at rows/columns 4:12. Conv1 1→16, Conv2 16→32,
3×3 each, flatten→10 classes. Plain uses stride2/ReLU; blur uses stride1/ReLU/fixed binomial3
depthwise stride2. Both have 9930 trainable parameters and a 4×4 final grid. Augmented uses
plain architecture and a shared per-batch uniform dy,dx in {-1,0,1}. Identical init and sample
orders across modes. Four axial ±1 test translations; no digit pixel is cropped.
Operator identities use separate circular-boundary Sobel/ReLU tests, not the trained CNN.
One-pixel unaligned MAE is a defined phase-sensitivity diagnostic, not strict equivariance error.

Track B: parity labels, odd=1, threshold0.5; clean-trained versus aligned-cue-trained CNN.
The 4×4 top-left cue lies outside original digit pixels: even=.25, odd=1.
Aligned/reversed cues deliberately use held-out labels for controlled interventions.
Random cues use a fixed seed across all models; cue-only erases digit pixels and keeps aligned cue.
No cue mixing coefficient or threshold was tuned on the held-out set. Test set is a diagnostic
intervention set, not a newly established natural-distribution benchmark.

Reference results are in reference-results/, checkpoints in checkpoints/.
experiment.py writes predictions, metrics, training loss and new checkpoints;
plots.py reconstructs confusion counts from saved predictions and creates four scientific plots.
a_class_metrics.csv holds per-class TP/FP/TN/FN/Precision/Recall/F1 for clean and shifted conditions.
b_metrics.csv holds full binary counts and metrics for each condition/seed.
b_paired.csv joins sample IDs to count aligned→reversed flips.
The illustrative corner sample is selected by maximum measured score change and labeled accordingly.
CPU train_seconds is elapsed training-loop time, not a deployment latency benchmark.

Primary sources:
https://proceedings.mlr.press/v97/zhang19a.html
https://github.com/adobe/antialiased-cnns
https://arxiv.org/abs/2004.07780
https://github.com/rgeirhos/shortcut-perspective
https://www.nature.com/articles/s41467-019-08987-4
