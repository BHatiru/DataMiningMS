"""Generate training/eval plots from saved metric logs.

Inputs:
    results/transfer_learning_gat/results.json
    results/transfer_learning_gat/pretrain_history.json
    results/improved_gat/summary.json

Outputs (PNG @ 150 dpi, also same names with .pdf):
    results/figures/01_pretrain_curve.png
    results/figures/02_transfer_training_curves.png
    results/figures/03_transfer_smape_curves.png
    results/figures/04_lr_schedules.png
    results/figures/05_test_mae_comparison.png
    results/figures/06_improved_gat_per_fold.png
    results/figures/07_parity_fully_finetuned.png
    results/figures/08_history_grid.png
"""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES  = ROOT / "results"
OUT  = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# ---------------------------------------------------------------------------
tl = json.load(open(RES / "transfer_learning_gat" / "results.json"))
pretrain = json.load(open(RES / "transfer_learning_gat" / "pretrain_history.json"))
ig_sum = json.load(open(RES / "improved_gat" / "summary.json"))

CONDS = {
    "from_scratch":     ("From-scratch (control)", "tab:gray"),
    "frozen_backbone":  ("Frozen backbone + new head", "tab:orange"),
    "fully_finetuned":  ("Pretrained → fully fine-tuned", "tab:blue"),
}


def savefig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}.png")


# ---------------------------------------------------------------------------
# 1. Pretraining curve on matbench_mp_e_form
hist = pretrain["history"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, len(hist["val_mae"]) + 1), hist["val_mae"],
        color="tab:purple", lw=2)
ax.axhline(pretrain["best_val_mae"], color="tab:purple", ls="--", lw=1,
           label=f"best = {pretrain['best_val_mae']:.4f}")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation MAE (eV/atom)")
ax.set_title("Pretraining on matbench_mp_e_form (40K subsample)")
ax.legend()
savefig(fig, "01_pretrain_curve")

# ---------------------------------------------------------------------------
# 2. Transfer-learning val MAE curves: one panel per condition
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
for ax, (cond, (label, color)) in zip(axes, CONDS.items()):
    folds = tl["per_fold"][cond]
    for fid, r in folds.items():
        h = r["history"]["val_mae"]
        ax.plot(range(1, len(h) + 1), h, alpha=0.85, lw=1.5, label=f"fold {fid}")
    ax.set_title(label)
    ax.set_xlabel("Epoch")
    ax.legend(fontsize=8, loc="upper right")
axes[0].set_ylabel("Validation MAE (eV/atom)")
fig.suptitle("Perovskite fine-tuning — validation MAE per epoch", y=1.02)
savefig(fig, "02_transfer_training_curves")

# ---------------------------------------------------------------------------
# 3. SMAPE curves (only available where SMAPE was tracked = fully_finetuned + later)
fig, ax = plt.subplots(figsize=(8, 4.2))
for cond, (label, color) in CONDS.items():
    for fid, r in tl["per_fold"][cond].items():
        h = r["history"].get("val_smape")
        if h is None or len(h) == 0:
            continue
        ax.plot(range(1, len(h) + 1), h, alpha=0.7, lw=1.4,
                label=f"{label} f{fid}", color=color if fid == "0" else None)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation SMAPE (%)")
ax.set_title("Validation SMAPE during fine-tuning")
ax.legend(fontsize=8, ncol=2)
savefig(fig, "03_transfer_smape_curves")

# ---------------------------------------------------------------------------
# 4. LR schedules for fully fine-tuned folds
fig, ax = plt.subplots(figsize=(7, 4))
for fid, r in tl["per_fold"]["fully_finetuned"].items():
    lr = r["history"]["lr"]
    ax.plot(range(1, len(lr) + 1), lr, lw=1.5, label=f"fold {fid}")
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Learning rate")
ax.set_title("ReduceLROnPlateau schedule (fully fine-tuned, 5 folds)")
ax.legend(fontsize=8)
savefig(fig, "04_lr_schedules")

# ---------------------------------------------------------------------------
# 5. Final test-MAE comparison across all approaches
labels, means, stds, colors = [], [], [], []

# improved_gat (eV/cell)
labels.append("Improved GAT\n(eV/cell)")
means.append(ig_sum["mean_metrics"]["MAE"]["mean"])
stds.append(ig_sum["mean_metrics"]["MAE"]["std"])
colors.append("tab:green")

# transfer learning conditions (eV/cell)
for cond, (label, color) in CONDS.items():
    s = tl["summary"][cond]
    if s is None:
        continue
    labels.append(f"{label}\n(eV/cell, n={s['n_folds']})")
    means.append(s["per_cell"]["MAE_mean"])
    stds.append(s["per_cell"]["MAE_std"])
    colors.append(color)

# external references
labels.append("ALIGNN\n(leaderboard)")
means.append(0.0288); stds.append(0.0); colors.append("tab:red")
labels.append("CGCNN baseline\n(team)")
means.append(0.06); stds.append(0.0); colors.append("dimgray")

x = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(11, 4.5))
bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
for b, m in zip(bars, means):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
            f"{m:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("Test MAE (eV/unit cell)")
ax.set_title("Final test MAE — all evaluated approaches")
ax.set_ylim(0, max(means) * 1.18)
savefig(fig, "05_test_mae_comparison")

# ---------------------------------------------------------------------------
# 6. Per-fold breakdown for improved_gat (4 metrics)
folds = ig_sum["folds"]
n = len(folds)
metrics = ["MAE", "RMSE", "R2", "SMAPE"]
fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
for ax, m in zip(axes.flat, metrics):
    vals = [f[m] for f in folds]
    ax.bar(range(1, n + 1), vals, color="tab:green", edgecolor="black", linewidth=0.8)
    mean = np.mean(vals)
    ax.axhline(mean, color="black", ls="--", lw=1, label=f"mean = {mean:.4f}")
    ax.set_xlabel("Fold")
    ax.set_ylabel(m + (" (%)" if m == "SMAPE" else (" (eV)" if m in ("MAE", "RMSE") else "")))
    ax.set_title(f"Improved GAT — {m} per fold")
    ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, "06_improved_gat_per_fold")

# ---------------------------------------------------------------------------
# 7. Parity plot (fully fine-tuned, all 5 folds combined, eV/unit cell)
all_p, all_t = [], []
for fid, r in tl["per_fold"]["fully_finetuned"].items():
    all_p.extend(r["preds_per_cell"])
    all_t.extend(r["targets_per_cell"])
all_p = np.asarray(all_p); all_t = np.asarray(all_t)
mae_cell = np.mean(np.abs(all_p - all_t))
ss_res = np.sum((all_t - all_p) ** 2)
ss_tot = np.sum((all_t - all_t.mean()) ** 2)
r2 = 1 - ss_res / ss_tot

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(all_t, all_p, s=8, alpha=0.4, edgecolor="none", color="tab:blue")
lo, hi = float(min(all_t.min(), all_p.min())), float(max(all_t.max(), all_p.max()))
ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="y = x")
ax.set_xlabel("True formation energy (eV/unit cell)")
ax.set_ylabel("Predicted formation energy (eV/unit cell)")
ax.set_title(f"Pretrained → Fine-tuned GAT  |  MAE={mae_cell:.4f}  R²={r2:.4f}")
ax.legend()
ax.set_aspect("equal", adjustable="datalim")
savefig(fig, "07_parity_fully_finetuned")

# ---------------------------------------------------------------------------
# 8. Combined history grid: pretrain curve + fully_finetuned val MAE + train loss + LR
fig, axes = plt.subplots(2, 2, figsize=(12, 7))

# pretrain
ax = axes[0, 0]
ax.plot(range(1, len(hist["val_mae"]) + 1), hist["val_mae"], color="tab:purple", lw=2)
ax.set_title("Pretraining: MP val MAE (eV/atom)")
ax.set_xlabel("Epoch"); ax.set_ylabel("MAE")

# val MAE finetune
ax = axes[0, 1]
for fid, r in tl["per_fold"]["fully_finetuned"].items():
    ax.plot(range(1, len(r["history"]["val_mae"]) + 1), r["history"]["val_mae"],
            lw=1.4, alpha=0.85, label=f"fold {fid}")
ax.set_title("Fine-tune: val MAE (eV/atom)")
ax.set_xlabel("Epoch"); ax.set_ylabel("MAE"); ax.legend(fontsize=8)

# train loss finetune
ax = axes[1, 0]
for fid, r in tl["per_fold"]["fully_finetuned"].items():
    ax.plot(range(1, len(r["history"]["train_loss"]) + 1), r["history"]["train_loss"],
            lw=1.4, alpha=0.85, label=f"fold {fid}")
ax.set_title("Fine-tune: train MSE loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE"); ax.legend(fontsize=8)
ax.set_yscale("log")

# LR
ax = axes[1, 1]
for fid, r in tl["per_fold"]["fully_finetuned"].items():
    ax.plot(range(1, len(r["history"]["lr"]) + 1), r["history"]["lr"],
            lw=1.4, alpha=0.85, label=f"fold {fid}")
ax.set_title("Fine-tune: learning rate")
ax.set_xlabel("Epoch"); ax.set_ylabel("LR"); ax.set_yscale("log"); ax.legend(fontsize=8)

fig.suptitle("Training-history overview", y=1.02, fontsize=13)
fig.tight_layout()
savefig(fig, "08_history_grid")

# ---------------------------------------------------------------------------
# 9. Improved-GAT train vs val MAE curves (the proper train-val curve, 5 folds)
ig_hist_path = RES / "improved_gat" / "all_histories.json"
if ig_hist_path.exists():
    ig_hists = json.load(open(ig_hist_path))

    # 9a. Per-fold train vs val MAE (5 panels)
    fids = sorted(ig_hists.keys(), key=int)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for ax, fid in zip(axes, fids):
        h = ig_hists[fid]
        ep = h["epoch"]
        ax.plot(ep, h["train_mae"], color="tab:blue", lw=1.6, label="Train MAE")
        ax.plot(ep, h["val_mae"],   color="tab:red",  lw=1.6, label="Val MAE")
        ax.axvline(h["best_epoch"], color="black", ls=":", lw=1,
                   label=f"best ep {h['best_epoch']}")
        ax.set_title(f"Fold {int(fid)+1}  (best val MAE = {h['best_val_mae']:.4f})")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("MAE (eV/unit cell)")
    fig.suptitle("Improved GAT — train vs validation MAE per fold", y=1.02, fontsize=13)
    fig.tight_layout()
    savefig(fig, "09_improved_gat_trainval_curves")

    # 9b. Overlayed val MAE curves (1 panel) + train MAE faint
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(fids)))
    for c, fid in zip(cmap, fids):
        h = ig_hists[fid]
        ax.plot(h["epoch"], h["train_mae"], color=c, lw=1.0, alpha=0.4, ls="--")
        ax.plot(h["epoch"], h["val_mae"],   color=c, lw=1.6, alpha=0.9,
                label=f"fold {int(fid)+1}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MAE (eV/unit cell)")
    ax.set_title("Improved GAT — train (dashed) and val (solid) MAE, 5 folds")
    ax.legend(fontsize=9, loc="upper right")
    savefig(fig, "10_improved_gat_overlay_curves")

    # 9c. Val SMAPE curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, fid in zip(cmap, fids):
        h = ig_hists[fid]
        ax.plot(h["epoch"], h["val_smape"], color=c, lw=1.6, label=f"fold {int(fid)+1}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation SMAPE (%)")
    ax.set_title("Improved GAT — validation SMAPE per epoch")
    ax.legend(fontsize=9)
    savefig(fig, "11_improved_gat_smape_curves")

    # 9d. Cosine-annealing LR schedule
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for c, fid in zip(cmap, fids):
        h = ig_hists[fid]
        ax.plot(h["epoch"], h["lr"], color=c, lw=1.4, label=f"fold {int(fid)+1}")
    ax.set_yscale("log"); ax.set_xlabel("Epoch"); ax.set_ylabel("Learning rate")
    ax.set_title("Improved GAT — CosineAnnealingWarmRestarts schedule")
    ax.legend(fontsize=8, ncol=5)
    savefig(fig, "12_improved_gat_lr")

    # 9e. Generalization gap (val MAE − train MAE) per fold
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for c, fid in zip(cmap, fids):
        h = ig_hists[fid]
        gap = np.array(h["val_mae"]) - np.array(h["train_mae"])
        ax.plot(h["epoch"], gap, color=c, lw=1.4, label=f"fold {int(fid)+1}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Val MAE − Train MAE (eV)")
    ax.set_title("Improved GAT — generalization gap (positive = overfitting risk)")
    ax.legend(fontsize=9)
    savefig(fig, "13_improved_gat_gen_gap")
else:
    print(f"  WARN: {ig_hist_path} not found, skipping figs 09–13")

# ---------------------------------------------------------------------------
# 14–16. Baseline GCN train-val curves (predecessor of ImprovedGAT)
bg_dir = RES / "baseline_gcn"
bg_hist_path = bg_dir / "all_histories.json"
if bg_hist_path.exists():
    bg_hists = json.load(open(bg_hist_path))
    bg_summary = json.load(open(bg_dir / "summary.json"))
    fids = sorted(bg_hists.keys(), key=int)

    # 14. Per-fold train vs val MAE
    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for ax, fid in zip(axes, fids):
        h = bg_hists[fid]
        ax.plot(h["epoch"], h["train_mae"], color="tab:blue", lw=1.6, label="Train MAE")
        ax.plot(h["epoch"], h["val_mae"],   color="tab:red",  lw=1.6, label="Val MAE")
        ax.axvline(h["best_epoch"], color="black", ls=":", lw=1,
                   label=f"best ep {h['best_epoch']}")
        ax.set_title(f"Fold {int(fid)+1}  (best val MAE = {h['best_val_mae']:.4f})")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_ylabel("MAE (eV/unit cell)")
    fig.suptitle("Baseline GCN (SimpleMPNN) — train vs validation MAE per fold", y=1.02, fontsize=13)
    fig.tight_layout()
    savefig(fig, "14_baseline_gcn_trainval_curves")

    # 15. Overlay
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(fids)))
    for c, fid in zip(cmap, fids):
        h = bg_hists[fid]
        ax.plot(h["epoch"], h["train_mae"], color=c, lw=1.0, alpha=0.4, ls="--")
        ax.plot(h["epoch"], h["val_mae"],   color=c, lw=1.6, alpha=0.9,
                label=f"fold {int(fid)+1}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MAE (eV/unit cell)")
    ax.set_title("Baseline GCN — train (dashed) and val (solid) MAE, 5 folds")
    ax.legend(fontsize=9)
    savefig(fig, "15_baseline_gcn_overlay_curves")

    # 16. Baseline GCN vs Improved GAT side-by-side val MAE (best fold each)
    if ig_hist_path.exists():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        # mean ± band per epoch using the shortest length
        def mean_band(hists, key):
            arrs = [h[key] for h in hists.values()]
            L = min(len(a) for a in arrs)
            stack = np.array([a[:L] for a in arrs])
            return np.arange(1, L + 1), stack.mean(0), stack.std(0)
        for label, hh, color in [("Baseline GCN", bg_hists, "tab:gray"),
                                  ("Improved GAT", ig_hists, "tab:green")]:
            x, m, s = mean_band(hh, "val_mae")
            ax.plot(x, m, color=color, lw=2, label=label)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Val MAE (eV/unit cell)")
        ax.set_title("Baseline GCN vs Improved GAT — mean val MAE ± std across 5 folds")
        ax.legend()
        savefig(fig, "16_gcn_vs_gat_val_mae")
else:
    print(f"  WARN: {bg_hist_path} not found, skipping figs 14–16")

# ---------------------------------------------------------------------------
# 17–20. Classical baselines (RF / GBR / Ridge / KNN)
cb_dir = RES / "classical_baselines"
lc_path = cb_dir / "learning_curves.json"
sw_path = cb_dir / "n_estimators_sweep.json"
cv_path = cb_dir / "cv_summary.json"
if lc_path.exists():
    lc = json.load(open(lc_path))

    # 17. Learning curves (perf vs train-set size) — 4 panels
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=False)
    for ax, (name, d) in zip(axes, lc.items()):
        sizes = np.array(d["train_sizes"])
        tr_m = np.array(d["train_mae_mean"]); tr_s = np.array(d["train_mae_std"])
        va_m = np.array(d["val_mae_mean"]);   va_s = np.array(d["val_mae_std"])
        ax.plot(sizes, tr_m, "o-", color="tab:blue", label="Train MAE")
        ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color="tab:blue", alpha=0.2)
        ax.plot(sizes, va_m, "s-", color="tab:red", label="Val MAE")
        ax.fill_between(sizes, va_m - va_s, va_m + va_s, color="tab:red", alpha=0.2)
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Training set size"); ax.legend(fontsize=8)
        ax.set_ylim(0, 0.7)  # clip out single-fold instabilities (Ridge @ small N)
    axes[0].set_ylabel("MAE (eV/unit cell)")
    fig.suptitle("Classical baselines — sklearn learning curves (3-fold CV)", y=1.02, fontsize=13)
    fig.tight_layout()
    savefig(fig, "17_classical_learning_curves")
else:
    print(f"  WARN: {lc_path} not found, skipping fig 17")

if sw_path.exists():
    sw = json.load(open(sw_path))
    # 18. n_estimators sweep — true train-vs-val curve
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, d) in zip(axes, sw.items()):
        ne = d["n_estimators"]
        ax.plot(ne, d["train_mae"], "o-", color="tab:blue", label="Train MAE")
        ax.plot(ne, d["val_mae"],   "s-", color="tab:red",  label="Val MAE")
        ax.set_xscale("log")
        ax.set_xlabel("n_estimators"); ax.set_ylabel("MAE (eV/unit cell)")
        ax.set_title(name.replace("_", " ").title())
        ax.legend()
    fig.suptitle("Tree ensembles — train-vs-val MAE over n_estimators", y=1.02, fontsize=13)
    fig.tight_layout()
    savefig(fig, "18_classical_n_estimators_sweep")
else:
    print(f"  WARN: {sw_path} not found, skipping fig 18")

if cv_path.exists():
    cv = json.load(open(cv_path))
    # 19. 5-fold final test MAE bar chart
    names  = list(cv.keys())
    means  = [cv[n]["mean"]["MAE"] for n in names]
    stds   = [cv[n]["std"]["MAE"] for n in names]
    r2s    = [cv[n]["mean"]["R2"]  for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(names, means, yerr=stds, capsize=4,
                color=["tab:olive", "tab:brown", "tab:cyan", "tab:pink"], edgecolor="black")
    axes[0].set_ylabel("Test MAE (eV/unit cell)")
    axes[0].set_title("Classical baselines — 5-fold test MAE")
    for i, (m, s) in enumerate(zip(means, stds)):
        axes[0].text(i, m + s + 0.005, f"{m:.4f}", ha="center", fontsize=9)
    axes[1].bar(names, r2s,
                color=["tab:olive", "tab:brown", "tab:cyan", "tab:pink"], edgecolor="black")
    axes[1].set_ylabel("Test R²")
    axes[1].set_title("Classical baselines — 5-fold test R²")
    for i, r in enumerate(r2s):
        axes[1].text(i, r + 0.01, f"{r:.3f}", ha="center", fontsize=9)
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    savefig(fig, "19_classical_cv_metrics")

    # 20. All-models comparison (GAT, baseline GCN, classical, leaderboard)
    labels, means, stds, colors = [], [], [], []
    if (RES / "improved_gat" / "summary.json").exists():
        s = json.load(open(RES / "improved_gat" / "summary.json"))
        labels.append("Improved GAT"); means.append(s["mean_metrics"]["MAE"]["mean"])
        stds.append(s["mean_metrics"]["MAE"]["std"]); colors.append("tab:green")
    if bg_hist_path.exists():
        s = json.load(open(bg_dir / "summary.json"))
        labels.append("Baseline GCN"); means.append(s["mean_metrics"]["MAE"]["mean"])
        stds.append(s["mean_metrics"]["MAE"]["std"]); colors.append("tab:gray")
    palette = {"random_forest": "tab:olive", "gradient_boosting": "tab:brown",
               "ridge": "tab:cyan", "knn": "tab:pink"}
    for n in cv:
        labels.append(n.replace("_", " ").title())
        means.append(cv[n]["mean"]["MAE"])
        stds.append(cv[n]["std"]["MAE"])
        colors.append(palette.get(n, "tab:purple"))
    al_dir = RES / "alignn_lite"
    if (al_dir / "summary.json").exists():
        s = json.load(open(al_dir / "summary.json"))
        labels.append("ALIGNN-lite (ours)")
        means.append(s["mean_metrics"]["MAE"]["mean"])
        stds.append(s["mean_metrics"]["MAE"]["std"])
        colors.append("tab:red")
    labels.append("ALIGNN (lit.)"); means.append(0.0288); stds.append(0.0); colors.append("dimgray")
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.8)
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005,
                f"{m:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, fontsize=9)
    ax.set_ylabel("Test MAE (eV/unit cell)")
    ax.set_title("All approaches compared (5-fold matbench CV)")
    ax.set_ylim(0, max(means) * 1.18)
    fig.tight_layout()
    savefig(fig, "20_all_models_comparison")
else:
    print(f"  WARN: {cv_path} not found, skipping figs 19/20")

# ---------------------------------------------------------------------------
# 21-24. ALIGNN-lite figures
al_dir = RES / "alignn_lite"
al_sum = al_dir / "summary.json"
al_hist = al_dir / "all_histories.json"
al_pred = al_dir / "predictions.json"
if al_sum.exists() and al_hist.exists():
    summary = json.load(open(al_sum))
    histories = json.load(open(al_hist))
    n_folds = len(histories)
    fold_keys = sorted(histories.keys(), key=lambda k: int(k))

    # 21. ALIGNN-lite per-fold val MAE curves
    fig, ax = plt.subplots(figsize=(8, 4.6))
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(fold_keys):
        h = histories[k]
        ep = h["epoch"]
        ax.plot(ep, h["val_mae"], color=cmap(i / max(n_folds - 1, 1)),
                lw=1.7, label=f"fold {int(k)+1} (best {h['best_val_mae']:.4f})")
    mean = summary["mean_metrics"]["MAE"]["mean"]
    std = summary["mean_metrics"]["MAE"]["std"]
    ax.axhline(mean, color="tab:red", ls="--", lw=1,
               label=f"5-fold test mean = {mean:.4f} ± {std:.4f}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation MAE (eV/unit cell)")
    ax.set_title("ALIGNN-lite — per-fold validation MAE")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_yscale("log")
    fig.tight_layout()
    savefig(fig, "21_alignn_lite_val_curves")

    # 22. ALIGNN-lite train vs val MAE per fold (small multiples)
    fig, axes = plt.subplots(1, n_folds, figsize=(3.4 * n_folds, 3.6),
                             sharey=True)
    if n_folds == 1:
        axes = [axes]
    for ax, k in zip(axes, fold_keys):
        h = histories[k]
        ax.plot(h["epoch"], h["train_mae"], color="tab:blue", lw=1.5, label="train")
        ax.plot(h["epoch"], h["val_mae"], color="tab:orange", lw=1.5, label="val")
        ax.axvline(h["best_epoch"], color="tab:green", ls=":", lw=1,
                   label=f"best ep {h['best_epoch']}")
        ax.set_title(f"Fold {int(k)+1}")
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("MAE (eV/unit cell)")
    fig.suptitle("ALIGNN-lite — train vs val MAE per fold", y=1.02)
    fig.tight_layout()
    savefig(fig, "22_alignn_lite_train_val")

    # 23. ALIGNN-lite parity plot (all folds combined)
    if al_pred.exists():
        preds = json.load(open(al_pred))
        ts = np.concatenate([np.array(preds[k]["true"]) for k in preds])
        ps = np.concatenate([np.array(preds[k]["pred"]) for k in preds])
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.scatter(ts, ps, s=6, alpha=0.35, color="tab:red", edgecolors="none")
        lo, hi = float(min(ts.min(), ps.min())), float(max(ts.max(), ps.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        mae_all = float(np.mean(np.abs(ts - ps)))
        r2_all = 1 - float(np.sum((ts - ps) ** 2) / np.sum((ts - ts.mean()) ** 2))
        ax.set_xlabel("True formation energy (eV/unit cell)")
        ax.set_ylabel("Predicted")
        ax.set_title(f"ALIGNN-lite parity — all 5 folds\nMAE={mae_all:.4f}, R²={r2_all:.4f}")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        fig.tight_layout()
        savefig(fig, "23_alignn_lite_parity")

    # 24. ALIGNN-lite vs SOTA leaderboard context
    leaderboard = [
        ("coGN",         0.0269, "tab:green"),
        ("ALIGNN",       0.0288, "tab:olive"),
        ("DeeperGATGNN", 0.0288, "tab:cyan"),
        ("coNGN",        0.0290, "tab:purple"),
        ("SchNet",       0.0342, "tab:gray"),
        ("MegNet",       0.0352, "tab:gray"),
        ("CGCNN",        0.0452, "tab:gray"),
    ]
    al_label = "ALIGNN-lite\n(ours)"
    names = [n for n, _, _ in leaderboard] + [al_label]
    vals = [v for _, v, _ in leaderboard] + [mean]
    cols = [c for _, _, c in leaderboard] + ["tab:red"]
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    cols = [cols[i] for i in order]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(np.arange(len(names)), vals, color=cols, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0006,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(names, rotation=15, fontsize=9)
    ax.set_ylabel("Test MAE (eV/unit cell)")
    ax.set_title("matbench_perovskites — ALIGNN-lite vs published leaderboard")
    ax.set_ylim(0, max(vals) * 1.18)
    fig.tight_layout()
    savefig(fig, "24_alignn_lite_vs_leaderboard")
else:
    print(f"  WARN: {al_sum} not found, skipping figs 21-24")


# ---------------------------------------------------------------------------
# Efficiency-aware analysis (figs 25-28)
# Headline contribution of the project: a Pareto re-framing of the leaderboard
# in which ALIGNN-lite is the best model under joint accuracy + efficiency
# constraints, even though larger published models hold the top raw-MAE spots.
bench_path = RES / "efficiency" / "benchmark.json"
if bench_path.exists():
    bench = json.load(open(bench_path))
    rows = {r["name"]: r for r in bench["results"]}

    # Estimated wall-clock training time per fold (seconds), from the team's
    # logs during runs on the RTX 5090. These are the best information we
    # have ΓÇö per-epoch wall-time was not logged directly.
    EST_TRAIN_SEC_PER_FOLD = {
        "Baseline GCN":              10 * 60,
        "Improved GAT":              30 * 60,
        "ALIGNN-lite":               13 * 60,
        "TL-GAT (fully fine-tuned)":  7 * 60,
    }
    for k, v in EST_TRAIN_SEC_PER_FOLD.items():
        if k in rows:
            rows[k]["train_sec_per_fold"] = v

    # Published baselines (matbench leaderboard, perovskites task).
    # MAE is the official 5-fold mean; param counts are taken from the cited
    # papers / repos. These rows are shown for context only.
    LIT = [
        ("coGN",          0.0269, 1_900_000, "tab:gray"),
        ("ALIGNN",        0.0288, 4_000_000, "tab:gray"),
        ("DeeperGATGNN",  0.0288, 1_400_000, "tab:gray"),
        ("coNGN",         0.0290, 1_700_000, "tab:gray"),
        ("SchNet",        0.0342,   450_000, "tab:gray"),
        ("MegNet",        0.0352,   190_000, "tab:gray"),
        ("CGCNN",         0.0452,   100_000, "tab:gray"),
    ]

    OUR_COL = {
        "Baseline GCN":               "tab:orange",
        "Improved GAT":               "tab:purple",
        "ALIGNN-lite":                "tab:red",
        "TL-GAT (fully fine-tuned)":  "tab:cyan",
    }

    # 25. Pareto: MAE vs parameter count (log-log).
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    for name, mae, p, c in LIT:
        ax.scatter(p, mae, color=c, s=55, marker="o", zorder=2)
        ax.annotate(name, (p, mae), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color="dimgray")
    for name, r in rows.items():
        ax.scatter(r["n_params"], r["test_MAE_per_cell"],
                   color=OUR_COL[name], s=110, marker="*", edgecolor="black",
                   linewidth=0.6, zorder=3, label=name)
        ax.annotate(name, (r["n_params"], r["test_MAE_per_cell"]),
                    xytext=(6, -10), textcoords="offset points",
                    fontsize=8, color=OUR_COL[name])
    ax.axhline(0.05, color="green", ls="--", lw=1.2, alpha=0.7,
               label="Project DM target (MAE < 0.05 eV/cell)")
    ax.set_xscale("log")
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("5-fold test MAE (eV / unit cell)")
    ax.set_title("Accuracy vs model size on matbench_perovskites\n"
                 "stars = our four models, dots = published leaderboard")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    savefig(fig, "25_pareto_mae_vs_params")

    # 26. Pareto: MAE vs GPU inference latency (ms / graph). Only our four
    # models are shown because we do not have published latency numbers.
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for name, r in rows.items():
        ax.scatter(r["latency_ms_per_graph"], r["test_MAE_per_cell"],
                   color=OUR_COL[name], s=160, marker="*", edgecolor="black",
                   linewidth=0.6, zorder=3, label=name)
        ax.annotate(name, (r["latency_ms_per_graph"], r["test_MAE_per_cell"]),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=9, color=OUR_COL[name])
    ax.axhline(0.05, color="green", ls="--", lw=1.2, alpha=0.7,
               label="Project DM target")
    ax.set_xlabel("GPU inference latency (ms / graph, batch 64, RTX 5090)")
    ax.set_ylabel("5-fold test MAE (eV / unit cell)")
    ax.set_title("Speed-accuracy trade-off (our models)")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    savefig(fig, "26_pareto_mae_vs_latency")

    # 27. Alternative leaderboard ranked by efficiency score
    # score = 1 / (MAE * latency_ms) — higher is better. Models that fail
    # the MAE<0.05 budget are shaded out to make the gating filter explicit.
    score_rows = []
    for name, r in rows.items():
        score = 1.0 / (r["test_MAE_per_cell"] * r["latency_ms_per_graph"])
        meets = r["test_MAE_per_cell"] < 0.05
        score_rows.append((name, score, meets))
    # Add literature points at our measured latencies (we do not have them);
    # we treat them only as accuracy reference. Skipped from the bar chart.
    score_rows.sort(key=lambda x: x[1], reverse=True)
    names = [s[0] for s in score_rows]
    scores = [s[1] for s in score_rows]
    cols = [OUR_COL[n] if m else "lightgray" for n, _, m in score_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.bar(np.arange(len(names)), scores, color=cols,
                  edgecolor="black", linewidth=0.7)
    for b, v, (n, _, m) in zip(bars, scores, score_rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(scores) * 0.01,
                f"{v:.0f}", ha="center", va="bottom", fontsize=9,
                color="black" if m else "gray")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace(" (fully fine-tuned)", "\n(fine-tuned)")
                         for n in names], fontsize=9)
    ax.set_ylabel(r"Efficiency score = $1 / (\mathrm{MAE} \cdot \mathrm{latency}_{ms})$")
    ax.set_title("Efficiency-aware ranking on matbench_perovskites\n"
                 "(grey bar = does not meet MAE<0.05 eV/cell screening budget)")
    fig.tight_layout()
    savefig(fig, "27_efficiency_leaderboard")

    # 28. High-throughput screening capacity at MAE<0.05.
    # candidates / hour = throughput_graphs_per_s * 3600 (only models that meet
    # the MAE budget contribute; others are zero-bar to make filtering explicit).
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    cand_per_hour = []
    labels = []
    cols2 = []
    for name, r in rows.items():
        meets = r["test_MAE_per_cell"] < 0.05
        cand_per_hour.append(r["throughput_graphs_per_s"] * 3600 if meets else 0)
        labels.append(name); cols2.append(OUR_COL[name] if meets else "lightgray")
    order = np.argsort(cand_per_hour)[::-1]
    labels = [labels[i] for i in order]
    cand_per_hour = [cand_per_hour[i] for i in order]
    cols2 = [cols2[i] for i in order]
    bars = ax.bar(np.arange(len(labels)), cand_per_hour, color=cols2,
                   edgecolor="black", linewidth=0.7)
    for b, v in zip(bars, cand_per_hour):
        if v > 0:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.01,
                    f"{v/1e6:.1f}M", ha="center", va="bottom", fontsize=9)
        else:
            ax.text(b.get_x() + b.get_width() / 2, max(cand_per_hour) * 0.02,
                    "fails MAE budget", ha="center", va="bottom",
                    fontsize=8, color="gray", rotation=90)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels([n.replace(" (fully fine-tuned)", "\n(fine-tuned)")
                         for n in labels], fontsize=9)
    ax.set_ylabel("Candidate structures screened / hour\n"
                  "(GPU inference, batch 64)")
    ax.set_title("Screening throughput at the MAE<0.05 eV/cell budget")
    fig.tight_layout()
    savefig(fig, "28_screening_throughput")
else:
    print(f"  WARN: {bench_path} not found, skipping figs 25-28")

print(f"\nAll figures written to {OUT}")
