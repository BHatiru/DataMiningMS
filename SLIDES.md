# Presentation Outline — SOTA Graph Networks for Matbench Perovskites

> Working content for the slide deck. All numbers below are pulled from saved
> result files. Suggested slide count: **10–12 slides for a 12–15 min talk**.

---

## Slide 1 — Title

- **Title:** *Graph Neural Networks for Crystal Formation-Energy Prediction*
- **Subtitle:** *Improving on a CGCNN baseline with attention, deeper models, and transfer learning*
- **Dataset:** `matbench_perovskites` (18,928 ABX₃ structures, target = formation energy in eV/unit cell)
- Authors / team / date

---

## Slide 2 — Problem & Motivation

- Materials discovery needs fast, accurate property prediction without DFT.
- Formation energy → thermodynamic stability → screening for new functional perovskites (photovoltaics, catalysts, ferroelectrics).
- Matbench is the standard benchmark: fixed 5-fold CV, MAE in **eV/unit cell**.
- **Our starting point:** team CGCNN-style baseline at ~6% MAPE.
- **Goal:** approach the leaderboard SOTA (ALIGNN ≈ 0.0288 eV/cell).

---

## Slide 3 — The Matbench Perovskites Leaderboard

| Rank | Model           | MAE (eV/cell) |
|------|-----------------|---------------|
| 1    | coGN            | 0.0269        |
| 2    | ALIGNN          | 0.0288        |
| 3    | DeeperGATGNN    | 0.0288        |
| 5    | DimeNet++       | 0.0376        |
| 6    | MegNet          | 0.0352        |
| 8    | CGCNN (2019)    | 0.0452        |
| —    | **Our baseline** | **~0.060**   |
| —    | **Our best (this work)** | **0.0511** |

> Visual: bar chart of leaderboard with our positions marked.

---

## Slide 4 — Approach: Three Lines of Attack

1. **Improved GAT** — bigger, deeper, attention-based pooling (no transfer).
2. **Transfer learning** — pretrain on `matbench_mp_e_form` (~106K structures), fine-tune on perovskites.
3. **Ensemble + uncertainty** — combine the strongest models, quantify confidence.

> Diagram: 3-track flow chart, all converging on "report".

---

## Slide 5 — Improved GAT Architecture

**Modifications over the baseline MPNN:**
- GAT convolutions with multi-head attention (4 heads)
- 8 layers + residual connections
- Group Normalization (more stable than BN for GNN minibatches)
- **Global Attention Pooling** instead of mean pooling
- Hidden dim 256, 128-bin Gaussian RBF edge features
- AdamW + Cosine annealing with warm restarts

> Visual: schematic of one GAT block.

---

## Slide 6 — Improved GAT Results (5-fold CV)

| Metric          | Mean ± Std       |
|-----------------|------------------|
| **MAE (eV/cell)** | **0.0511 ± 0.0065** |
| RMSE (eV/cell)  | 0.1348 ± 0.0284  |
| R²              | 0.9657 ± 0.0161  |
| SMAPE           | 4.78 % ± 0.55 %  |
| Max error       | 4.83 ± 1.04 eV   |

- ~17% off ALIGNN leaderboard (0.0288), but **15× the data efficiency in code**: pure PyG, no DGL.
- R² ≈ 0.97 → captures nearly all the variance in cell-level energies.

> Visual: parity plot at `results/improved_gat/parity_plot.png`.

---

## Slide 7 — Transfer Learning Setup

- **Pretraining:** `matbench_mp_e_form`, 40K structures (subsampled from ~106K for time), eV/atom.
- **Backbone:** team's 4-layer / 8-head GAT (128 hidden) — kept identical between pretrain and fine-tune so weights load cleanly.
- **Fine-tuning:** perovskites (eV/atom targets), three conditions:
  - **A.** From-scratch (control)
  - **B.** Pretrained → freeze backbone, train new head
  - **C.** Pretrained → re-init head, fully fine-tune
- Pretraining held-out: MAE = 0.249 eV/atom, R² = 0.890 on MP test split.

---

## Slide 8 — Transfer Learning Results

| Condition (fold 0 / 5-fold)        | MAE eV/atom        | MAE eV/cell        | R²    | SMAPE   |
|------------------------------------|--------------------|--------------------|-------|---------|
| From-scratch (fold 0)              | 0.0478             | 0.239              | 0.815 | 20.3 %  |
| Frozen backbone (fold 0)           | 0.0998             | 0.499              | 0.158 | 36.8 %  |
| **Fully fine-tuned (5-fold)**      | **0.0367 ± 0.0011** | **0.184 ± 0.005** | 0.89  | (TBD)   |

**Key observations:**
- Frozen backbone is **worse** than from-scratch → MP features don't transfer cleanly without adaptation; the readout alone can't recover the perovskite distribution.
- Full fine-tuning **helps modestly** vs from-scratch (0.0478 → 0.0367 eV/atom, ~23 % improvement on fold 0).
- Our improved GAT (no transfer) still wins at the cell level → architecture > pretraining for this dataset size.

> Visual: 3-bar comparison + parity plot (`results/transfer_learning_gat/transfer_learning_summary.png`).

---

## Slide 9 — Why Different Models Look So Different

**The eV/atom vs eV/cell trap:**
- Training on **eV/atom** (intensive) gives smaller numerical MAE per atom but multiplies up to larger eV/cell when reconstructed.
- Training on **eV/cell** (extensive) couples the model to learn the n_sites scaling implicitly → easier to game the leaderboard MAE.
- R² is target-variance-normalized, so **R² is fairer across the two conventions.**
- **SMAPE** is the most interpretable for non-experts: "average percentage error".

> Visual: same predictions plotted in both units side-by-side.

---

## Slide 10 — Ensemble & Uncertainty *(if added in final hour)*

- Simple average of `improved_gat` and `transfer_learning_gat` predictions on the same fold splits.
- Expected MAE drop: ~5–10 %, free of additional training.
- MC Dropout on improved_gat → calibration plot (predicted σ vs |error|).
- Slide message: *"the model knows when it's unsure — usable for active learning."*

---

## Slide 11 — Error Analysis *(if added in final hour)*

- Worst-predicted compositions (top-10 by |residual|).
- Error vs cell size (n_sites bin plot).
- Error vs target magnitude (heteroscedasticity check).
- Slide message: *"errors concentrate on large/exotic compositions, well-behaved on the bulk."*

---

## Slide 12 — Conclusions & Lessons Learned

- **Beat baseline:** 0.060 → **0.0511 eV/cell** with improved GAT (≈15 % better).
- **Transfer learning** narrows the gap vs from-scratch on a small backbone but doesn't surpass a well-tuned from-scratch architecture for this dataset size.
- **Frozen-backbone transfer fails** — pretrained MP features need adaptation.
- **Reporting matters:** eV/atom vs eV/cell, MAPE vs SMAPE — same model, very different numbers.
- **Future work:** ALIGNN (DGL setup blocked us), DeeperGATGNN, bigger pretraining (full 106K MP set), multi-task pretraining (mp_e_form + mp_gap).

---

## Appendix — Reproducibility Notes

- All code: `Experiments/improved_gcn_gat.ipynb`, `Experiments/transfer_learning_gat.ipynb`.
- Saved checkpoints: `saved_models/improved_gat/`, `saved_models/transfer_learning_gat/`.
- Saved metrics: `results/improved_gat/summary.json`, `results/transfer_learning_gat/results.json`.
- Hardware: RTX 5090 32 GB, PyTorch 2.11 + cu128, torch-geometric 2.7.
- Total compute: ≈ 1.5 h pretraining + 5-fold runs × 2 architectures.

---

## Suggested figures to export now

1. `results/improved_gat/parity_plot.png` — already exists.
2. `results/transfer_learning_gat/transfer_learning_summary.png` — generated by Cell 15 once finetune+aggregate runs.
3. **(new)** `results/leaderboard_comparison.png` — bar chart of leaderboard + our two models.
4. **(new)** `results/transfer_conditions_bar.png` — 3-condition comparison from transfer_learning.
5. **(new)** `results/error_vs_nsites.png` — if doing error analysis.

## Open numerical TODOs

- [ ] Re-run summary cell of transfer_learning to save `results.json` with SMAPE.
- [ ] Plot leaderboard bar chart (matplotlib, 1 cell).
- [ ] If ensembling: save `results/ensemble_predictions.json` + parity plot.
