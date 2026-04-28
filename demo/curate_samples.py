"""Pre-compute a curated list of showcase samples for the live demo.

Strategy:
- Use fold-0 test set (3,786 perovskites). Both checkpoints we want to compare
  (`scratch_fold0.pt` baseline and `finetune_fold0.pt` ours) were validated on
  exactly this split, so the comparison is apples-to-apples.
- Run baseline + ours over the entire fold-0 test set once.
- Pick:
    * 6 "showcase wins"   : ours is excellent (low |err|) AND baseline is poor
                            (high |err|). The bigger the gap, the better demo.
    * 3 "ours nails it"   : both correct, ours basically perfect (sanity check).
    * 3 "honest failure"  : ours is also off (so the demo doesn't look cherry-picked).

Output: demo/showcase_samples.json — list of dicts with structure (cif),
formula, true_per_atom, pred_baseline_per_atom, pred_ours_per_atom, n_sites,
plus a 'category' tag.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from matbench.bench import MatbenchBenchmark

sys.path.insert(0, str(Path(__file__).parent))
from gat_model import load_checkpoint, predict_per_atom

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "saved_models" / "transfer_learning_gat"
OUT_PATH = Path(__file__).parent / "showcase_samples.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# --- Load fold-0 test set --------------------------------------------------
print("Loading matbench_perovskites fold 0 test set...")
mb = MatbenchBenchmark(autoload=False, subset=["matbench_perovskites"])
task = list(mb.tasks)[0]
task.load()
te_inputs, te_targets = task.get_test_data(0, include_target=True)
te_inputs = list(te_inputs)
te_targets = np.asarray(te_targets, dtype=np.float32)  # eV / unit cell
n_sites = np.array([len(s) for s in te_inputs], dtype=np.int32)
te_per_atom = te_targets / n_sites
print(f"  test set: {len(te_inputs)} structures")

# --- Load both models -------------------------------------------------------
print("Loading checkpoints...")
baseline = load_checkpoint(str(CKPT_DIR / "scratch_fold0.pt"), DEVICE)
ours = load_checkpoint(str(CKPT_DIR / "finetune_fold0.pt"), DEVICE)

# --- Predict all -----------------------------------------------------------
print("Predicting on fold-0 test set...")
preds_baseline = np.zeros(len(te_inputs), dtype=np.float32)
preds_ours = np.zeros(len(te_inputs), dtype=np.float32)
for i, s in enumerate(te_inputs):
    preds_baseline[i] = predict_per_atom(baseline, s, DEVICE)
    preds_ours[i] = predict_per_atom(ours, s, DEVICE)
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(te_inputs)}")

err_baseline = np.abs(preds_baseline - te_per_atom)
err_ours = np.abs(preds_ours - te_per_atom)
gap = err_baseline - err_ours  # positive = ours is better

print(f"  baseline MAE/atom: {err_baseline.mean():.5f}")
print(f"  ours     MAE/atom: {err_ours.mean():.5f}")

# --- Pick samples ----------------------------------------------------------
def pick(idx_list, k, category):
    out = []
    for i in idx_list[:k]:
        s = te_inputs[i]
        out.append({
            "category": category,
            "index": int(i),
            "formula": s.composition.reduced_formula,
            "full_formula": s.formula,
            "n_sites": int(n_sites[i]),
            "spacegroup": s.get_space_group_info()[0],
            "true_per_atom": float(te_per_atom[i]),
            "true_per_cell": float(te_targets[i]),
            "pred_baseline_per_atom": float(preds_baseline[i]),
            "pred_ours_per_atom": float(preds_ours[i]),
            "abs_err_baseline_per_atom": float(err_baseline[i]),
            "abs_err_ours_per_atom": float(err_ours[i]),
            "cif": s.to(fmt="cif"),
        })
    return out


# Showcase wins: ours excellent (<0.02), baseline poor; rank by gap.
ours_excellent = np.where(err_ours < 0.02)[0]
showcase_idx = ours_excellent[np.argsort(-gap[ours_excellent])]
wins = pick(list(showcase_idx), 6, "showcase_win")

# Both perfect: ours error < 0.005, baseline also reasonable
both_great = np.where((err_ours < 0.005) & (err_baseline < 0.05))[0]
both_great = both_great[np.argsort(err_ours[both_great])]
nails = pick(list(both_great), 3, "ours_nails_it")

# Honest failures: ours error in top quartile (~> 0.07)
ours_bad = np.where(err_ours > np.quantile(err_ours, 0.95))[0]
ours_bad = ours_bad[np.argsort(-err_ours[ours_bad])]
# avoid ones already in wins/nails
used = {x["index"] for x in wins + nails}
ours_bad = [i for i in ours_bad if i not in used]
fails = pick(ours_bad, 3, "honest_failure")

samples = wins + nails + fails

OUT_PATH.write_text(json.dumps({
    "fold": 0,
    "n_test": int(len(te_inputs)),
    "baseline_mae_per_atom": float(err_baseline.mean()),
    "ours_mae_per_atom": float(err_ours.mean()),
    "samples": samples,
}, indent=2))
print(f"\nWrote {len(samples)} curated samples -> {OUT_PATH}")
for s in samples:
    print(f"  [{s['category']:15s}] {s['formula']:20s} "
          f"true={s['true_per_atom']:+.4f}  "
          f"base={s['pred_baseline_per_atom']:+.4f} (|e|={s['abs_err_baseline_per_atom']:.4f})  "
          f"ours={s['pred_ours_per_atom']:+.4f} (|e|={s['abs_err_ours_per_atom']:.4f})")
