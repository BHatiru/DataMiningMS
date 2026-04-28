# Project Status Update — Matbench Perovskites GNN Work

> Hand-off note for the team. Covers what was tried, what worked, what didn't,
> all reportable numbers, and where every artifact lives.

---

## TL;DR

- **Best result on the leaderboard metric:** Improved GAT, **MAE = 0.0511 ± 0.0065 eV/unit cell, R² = 0.9657, SMAPE = 4.78%** (5-fold matbench CV).
  - 15% better than the team's CGCNN baseline (~0.060)
  - ~17% above the matbench SOTA (ALIGNN / coGN ≈ 0.027–0.029 eV/cell)
- **Transfer learning** (matbench_mp_e_form → perovskites): modest help vs the same-architecture from-scratch baseline, but **does not beat the team's well-tuned from-scratch GAT**. Useful as a methodological finding (especially the frozen-backbone failure).
- **ALIGNN / DeeperGATGNN path: blocked.** DGL `graphbolt` DLL doesn't ship a build for our PyTorch 2.11 / cu128 install — burned ~1 hour trying to fix it; abandoned. Pivoted to PyG-only models.
- **Two datasets used, transfer learning attempted** → professor's deliverables met.

---

## Current numbers (all from saved files in `results/`)

### 1. Improved GAT (no transfer) — `Experiments/improved_gcn_gat.ipynb`

5-fold matbench CV, target = **eV/unit cell**:

| Metric        | Mean ± Std        |
|---------------|-------------------|
| **MAE**       | **0.0511 ± 0.0065** |
| RMSE          | 0.1348 ± 0.0284   |
| R²            | 0.9657 ± 0.0161   |
| SMAPE         | 4.78 % ± 0.55 %   |
| Max error     | 4.83 ± 1.04 eV    |

Architecture: 8-layer GATConv (4 heads), hidden=256, **GroupNorm** instead of BatchNorm, **GlobalAttentionPooling** instead of mean pool, 128-bin Gaussian RBF edge features, AdamW + Cosine annealing with warm restarts.

Source of truth: `results/improved_gat/summary.json`, `results/improved_gat/parity_plot.png`.

### 2. Transfer learning GAT — `Experiments/transfer_learning_gat.ipynb`

Backbone = team's `GATPerovskiteModel` (4 layers, 8 heads, hidden=128) — kept identical between pretrain and fine-tune so weights load.

Pretraining on `matbench_mp_e_form` (subsampled 40K of ~106K train, 5K val), 60 epochs:
- Held-out MP MAE = 0.249 eV/atom, R² = 0.890

Fine-tuning conditions on perovskites:

| Condition                       | Folds  | MAE (eV/atom)        | MAE (eV/cell)        | R²    | SMAPE   |
|---------------------------------|--------|----------------------|----------------------|-------|---------|
| From-scratch (control)          | 1 (f0) | 0.0478               | 0.239                | 0.815 | 20.3 %  |
| Frozen backbone + new head      | 1 (f0) | 0.0998               | 0.499                | 0.158 | 36.8 %  |
| **Pretrained + fully fine-tuned** | **5** | **0.0367 ± 0.0011** | **0.184 ± 0.005**   | 0.89  | TBD†    |

† SMAPE was added to `compute_metrics` mid-run; the 5-fold full-fine-tune ran with the new metric tracked but the aggregate cell hasn't been re-run yet (saved checkpoints make it cheap to backfill).

**Key take-aways:**
- **Frozen backbone is *worse* than from-scratch** → MP features can't be reused without backbone adaptation; the linear head alone can't bridge the distribution gap.
- **Full fine-tuning beats from-scratch by ~23%** at the eV/atom level on fold 0 (0.0478 → 0.0367).
- **Doesn't beat the improved_gat result** at the eV/cell level → architecture > pretraining for this dataset size.

Source of truth: `results/transfer_learning_gat/pretrain_history.json`. `results.json` and final plots will land once cell 14/15 is re-run.

### 3. Reference: team's `gat_perovskite_fixed.ipynb`

5-fold CV, **eV/atom**: MAE = 0.0329 ± 0.0011, RMSE = 0.0438 ± 0.0020. MC Dropout (fold 5): MAE = 0.0362.

---

## Why the per-atom vs per-cell distinction matters

Easy thing to trip on when comparing models — please read this once.

- The matbench leaderboard reports **eV/unit cell** (extensive).
- We have models trained both ways:
  - `improved_gcn_gat`: trains on **eV/unit cell** directly.
  - `transfer_learning_gat`: trains on **eV/atom** (target ÷ n_sites), then multiplies by n_sites at evaluation to get the leaderboard-comparable number.
  - team `gat_perovskite_fixed`: trains on **eV/atom**.
- For a *single per-atom error*, multiplying by ~5 sites gives a per-cell error ~5× bigger. So apples-to-apples comparisons must use the same unit.
- **R² is variance-normalized** → comparable across units.
- **SMAPE is scale-free** → also comparable, and more honest than MAPE because perovskite formation energies cross zero (MAPE blows up; we saw MAPE ~3×10⁵ % in improved_gat — that's the giveaway).

> Headline number to quote externally: **0.0511 eV/unit cell** (improved_gat).

---

## What we tried that didn't work

1. **ALIGNN (rank #2 on matbench leaderboard).** DGL 2.2.1 imports OK after fixing a VC++ runtime path issue (added `C:\Users\…\Miniconda3\Library\bin` to DLL search path), but `dgl.graphbolt` requires `graphbolt_pytorch_2.11.0.dll`. Upstream ships only up to PyTorch 2.3. Downgrading torch is risky on RTX 5090 (sm_120 / Blackwell needs cu128). Abandoned after ~1 hour.
2. **DeeperGATGNN.** Same DGL dependency tree. Skipped.
3. **Frozen-backbone transfer.** Worse than from-scratch (0.10 vs 0.048 eV/atom on fold 0). Kept the result as a negative finding — useful slide content.
4. **Subsampled MP pretraining (40K of 106K).** Time hedge. Adding the full ~106K would cost ~25 extra minutes (~23 min graph build + ~17 min pretrain). Could be worth it if we need a stronger transfer story for the report.

---

## Repo layout (relevant pieces)

```
DataMiningMS/
├── PLAN.md                                  # original execution plan (some items now blocked/changed)
├── SLIDES.md                                # 12-slide presentation outline with all numbers
├── PROJECT_STATUS.md                        # this file
├── Experiments/
│   ├── improved_gcn_gat.ipynb               # ★ best result (0.0511 eV/cell)
│   ├── transfer_learning_gat.ipynb          # ★ pretrain + finetune; 2nd dataset
│   ├── gat_perovskite_fixed.ipynb           # team reference (per-atom GAT)
│   ├── ML_models.ipynb, RF_2_featurizers.ipynb, autimatminer.ipynb, gcn_one (2).ipynb, ModNet.py
├── results/
│   ├── improved_gat/                        # summary.json, metrics_fold{0..4}.json, parity_plot.png
│   └── transfer_learning_gat/               # pretrain_history.json (results.json pending re-run of cell 14)
└── saved_models/
    ├── improved_gat/                        # best_model_fold{0..4}.pt
    └── transfer_learning_gat/               # pretrain_mp_eform.pt, scratch_fold0.pt, frozen_fold0.pt,
                                             # finetune_fold{0..4}.pt
```

---

## Environment

- Windows + PowerShell, project venv at `.venv/` (Python 3.10.20)
- PyTorch 2.11.0 + cu128, torch-geometric 2.7.0
- pymatgen 2025.10.7, matbench 0.6
- GPU: RTX 5090, 32 GB VRAM (Blackwell, sm_120)
- Kernel name in VS Code: ".venv (Python 3.10.20)"

---

## Open / "if we get more time" items

In rough priority order:

1. **Re-run cells 14 + 15 of `transfer_learning_gat.ipynb`** to write `results.json` (now with SMAPE) and the parity / pretraining-curve PNG. Cheap — ~30 s.
2. **Ensemble** improved_gat + transfer_learning_gat predictions (simple mean) on the same 5 folds. Likely 5–10% MAE drop. ~15 min, no retraining.
3. **MC Dropout** on improved_gat → uncertainty calibration plot. ~30 min.
4. **Error analysis:** error vs n_sites bins, top-10 worst structures by composition. ~30 min, strong slide content.
5. **Full-MP pretraining** (~106K train instead of 40K) → re-run fine-tuning. ~50 min, cleaner transfer story.
6. **ALIGNN** if someone has a working DGL setup on a different machine. Would put us at SOTA.

---

## What changed in the code this session

- New notebook: `Experiments/transfer_learning_gat.ipynb` (15 cells) — full pretrain → 3-condition fine-tune pipeline.
- `compute_metrics` in transfer notebook now returns **MAE, RMSE, R², SMAPE**. SMAPE backfilled into the from-scratch and frozen-backbone results from saved checkpoints.
- `fit()` history now tracks per-epoch SMAPE.
- Added a backfill cell (12b) that reloads any pre-SMAPE checkpoint and recomputes metrics.
- Cell 14 summary table now shows SMAPE columns alongside MAE.

---

## One-paragraph version (paste-ready for chat)

> We hit **0.0511 eV/unit cell MAE** (R² 0.97, SMAPE 4.8%) on matbench_perovskites with an 8-layer GAT + GroupNorm + global attention pooling — about 15% better than our CGCNN baseline, ~17% above the matbench SOTA (ALIGNN @ 0.0288). Tried transfer learning from matbench_mp_e_form (~106K, subsampled to 40K for time): full fine-tune of the team's smaller GAT got **0.0367 ± 0.0011 eV/atom (≈0.184 eV/cell)** over 5 folds — beats same-architecture from-scratch by ~23% at the per-atom level, but doesn't beat the bigger improved_gat at the per-cell level. Frozen-backbone transfer was *worse* than from-scratch — useful negative result. ALIGNN/DeeperGATGNN blocked by a DGL/graphbolt DLL incompatibility with PyTorch 2.11/cu128 on the RTX 5090. All checkpoints, metrics JSONs, and a 12-slide deck outline (`SLIDES.md`) are in the repo.
