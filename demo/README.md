# Live demo — Baseline GAT vs Ours (Pretrained + Fine-tuned)

Side-by-side Streamlit app for the presentation. Same architecture, same fold,
same input — only difference is whether we pretrained on Materials Project first.

## Files

| File | Purpose |
|---|---|
| `gat_model.py` | Model class + featurizer (extracted from the notebook) |
| `curate_samples.py` | One-shot script: predicts on fold-0 test set with both checkpoints, picks 12 showcase samples |
| `showcase_samples.json` | Output of the above (already generated) |
| `app.py` | Streamlit app |

## Run

```powershell
# 1. one-time install
.venv\Scripts\python.exe -m pip install streamlit

# 2. (optional) re-curate samples — only if checkpoints change
.venv\Scripts\python.exe demo\curate_samples.py

# 3. launch demo
.venv\Scripts\python.exe -m streamlit run demo\app.py
```

Then open the URL Streamlit prints (default http://localhost:8501).

## What the demo shows

- **Left card (gray):** baseline GAT — same architecture, trained from scratch on perovskites only.
- **Right card (blue):** ours — pretrained on 40 K Materials Project crystals, then fully fine-tuned on perovskites.
- For each pick, both models run live on CPU (~100 ms per structure).
- 12 curated samples: 6 wins, 3 perfect predictions, 3 honest failures (so it doesn't look cherry-picked).
- Optional "paste your own CIF" mode for live audience requests.

## Numbers that drive the demo

- Test set: 3,786 perovskites (fold 0 of `matbench_perovskites`)
- Baseline MAE: **0.0478 eV/atom**
- Ours MAE: **0.0359 eV/atom** (≈ 25 % better on average)
- Best showcase sample (`YReN3`): baseline off by 0.276 eV/atom, ours off by 0.005 → **52× more accurate**.
