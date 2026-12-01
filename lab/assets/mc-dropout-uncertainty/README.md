# Reproduce on CPU

Python 3.12.2; CPU single thread; versions are pinned in requirements.txt.
The experiment uses the real scikit-learn digits dataset, divides pixel values by 16, and uses stratified split seed 42.
Results contain the input SHA-256, exact split indices and all metrics.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py --out results
```

Do not select a checkpoint using the test set. Saved parameters: model-19.pt, model-31.pt, model-7.pt.
This is a CPU floating-point teaching experiment; it makes no GPU/NPU latency claims.
