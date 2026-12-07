# AdamW / t-SNE real-data experiments

Python 3.12, CPU. `digits.npz` is scikit-learn's bundled UCI optical digit
data, 1,797 images (8x8, values 0–16), labels 0–9.
Source: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
Original dataset: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiments.py --output rerun
```

The supplied data is read locally; no network is needed after dependencies
are installed. Both experiments run in one script. Split indices, environment,
per-run/per-class classification metrics, sample predictions, all 2D coordinates,
centroid distances and measured figures are included.

`adam_runs.csv` is final-epoch evaluation on a fixed 450-image exploratory holdout,
not independent final validation of a tuned winner. `accuracy_std` is sample SD
over three initialization seeds, not a confidence interval.
`all_pairs_spearman` uses all 1,613,706 distinct image pairs; class-centroid
Spearman uses 45 pairs, a different metric. Images with tied distances use
stable sample-index ordering for top-10 recall. Trustworthiness uses sklearn's
implementation, which has its own handling of distance ties.

`iterations` is sklearn `n_iter_` (zero-based last iteration index); 999
means the configured 1,000 iterations ran. `seconds` covers fit_transform only,
not metrics/plotting, and is not a hardware benchmark.

Paper algorithm screenshots are separately attributed in the articles and
are not repackaged as our own work.
