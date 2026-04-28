"""Patch Team3_P2.pptx with the actual experiment metrics.

Sources of truth (5-fold matbench_perovskites, eV/cell):
  - results/baseline_gcn/summary.json
  - results/improved_gat/summary.json
  - results/alignn_lite/summary.json
  - results/transfer_learning_gat/results.json (per_cell)
"""
from copy import deepcopy
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor

SRC = "Team3_P2.pptx"
DST = "Team3_P2.pptx"  # overwrite in place


# ---- text-level substitutions: (slide_idx_1based, old, new) ---------------
SUBS = [
    # ---------- Slide 15: Baseline GCN results --------------------------
    (15, "MAE: 0.0541 ± 0.0030", "MAE: 0.0560 ± 0.0034"),
    (15, "RMSE: 0.0797 ± 0.0031", "RMSE: 0.0816 ± 0.0048"),
    (15, "MAPE: 0.06 ± 0.01", "SMAPE: 5.59% ± 0.46"),
    (15, "SMAPE: 0.05 ± 0.00", "Max |error|: 0.864 ± 0.169"),
    (15, "R²: 0.9884 ± 0.0011", "R²: 0.9879 ± 0.0016"),

    # ---------- Slide 16: Improved GAT architecture ---------------------
    # Replace the buggy 4-layer/8-head/64-RBF description with the actual
    # improved_gat config (8 layers, 4 heads, hidden=256, 128-bin RBF,
    # global attention pooling).
    (16, "4 graph attention layers", "8 graph attention layers"),
    (16, "128-dimensional hidden features", "256-dimensional hidden features"),
    (16, "8 attention heads", "4 attention heads"),
    (16, "64-dimensional Gaussian RBF edge features",
         "128-bin Gaussian RBF edge features"),
    (16, "global mean pooling", "global attention pooling"),
    (16, "Parameters: 118,657, FP32",
         "Parameters: ~2.4 M, FP32 (8 × GATConv + GroupNorm)"),

    # ---------- Slide 17: Improved GAT hyperparameters ------------------
    (17, "Learning rate: 1e-3", "Learning rate: 3e-4"),
    (17, "Weight decay: 1e-5", "Weight decay: 1e-4"),
    (17, "Loss function: MSELoss",
         "Loss function: MSELoss + CosineAnnealingWarmRestarts (T_0=20)"),
    (17, "Edge feature dimension: 64", "Edge feature dimension: 128 (RBF bins)"),
    (17, "Graph pooling: global mean pooling",
         "Graph pooling: global attention pooling"),
    (17, "Max edges per graph: 1000", "Max neighbours per atom: 12 (cutoff 8 Å)"),

    # ---------- Slide 18: Improved GAT results --------------------------
    # The 0.03289 number came from the buggy per-atom notebook. Replace
    # with the correct per-cell improved_gat 5-fold values.
    (18, "MAE: 0.03289 ± 0.00111", "MAE: 0.0538 ± 0.0066"),
    (18, "RMSE: 0.04385 ± 0.00203", "RMSE: 0.1549 ± 0.0378"),
    (18, "R²: 0.91260 ± 0.00817", "R²: 0.9540 ± 0.0200"),

    # ---------- Slide 19: Transfer-learning GAT results -----------------
    # Replace the unverified zero-shot/fine-tune numbers with the actual
    # per-cell results from results/transfer_learning_gat/results.json.
    (19, "Results (Pre-Trained Zero-shot):",
         "Results (Frozen backbone, 1 fold, per cell):"),
    (19, "MAE: 0.92650", "MAE: 0.499"),
    (19, "RMSE: 0.93833", "RMSE: 0.676"),
    (19, "R²: -38.92775", "R²: 0.158"),
    (19, "MAPE: 427.128%", "SMAPE: 36.76%"),

    (19, "Results (Fine-Tuned):",
         "Results (Fully fine-tuned, 5-fold, per cell):"),
    (19, "MAE: 0.06215", "MAE: 0.184 ± 0.007"),
    (19, "RMSE: 0.08259", "RMSE: 0.244 ± 0.013"),
    (19, "R²: 0.65126", "R²: 0.892 ± 0.012"),
    (19, "MAPE: 36.431%", "SMAPE: 16.36% ± 0.63"),
]


# ---- new content for the results table on slide 26 -----------------------
# Columns: Model | MAE | RMSE | R² | SMAPE | Training Time (h)
TABLE_HEADER = ["Model", "MAE (eV/cell)", "RMSE (eV/cell)", "R²",
                "SMAPE", "Training Time (h)"]
TABLE_ROWS = [
    ["Baseline GCN",            "0.0560 ± 0.0034", "0.0816 ± 0.0048",
     "0.988 ± 0.002", "5.59% ± 0.46", "~1.0"],
    ["Improved GAT",            "0.0538 ± 0.0066", "0.1549 ± 0.0378",
     "0.954 ± 0.020", "4.94% ± 0.59", "~1.5"],
    ["TL-GAT (frozen, 1 fold)", "0.499",           "0.676",
     "0.158",         "36.76%",       "~5.0 (incl. pretrain)"],
    ["TL-GAT (fine-tuned)",     "0.184 ± 0.007",   "0.244 ± 0.013",
     "0.892 ± 0.012", "16.36% ± 0.63", "~3.5 (FT only)"],
    ["ALIGNN-lite (ours)",      "0.0408 ± 0.0013", "0.0658 ± 0.0042",
     "0.992 ± 0.001", "4.48% ± 0.30", "~1.1"],
]


def replace_in_runs(shape, old, new):
    """Replace `old` with `new` inside text runs of a shape, preserving font."""
    if not shape.has_text_frame:
        return False
    changed = False
    for para in shape.text_frame.paragraphs:
        # Try run-level replace first (preserves formatting).
        joined = "".join(r.text for r in para.runs)
        if old not in joined and old != para.text.strip():
            continue
        # Simple case: a single run holds the old string.
        for r in para.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                changed = True
                break
        else:
            # Fallback: collapse to one run with the new text. Loses any
            # mid-paragraph formatting but keeps the first run's font.
            new_full = joined.replace(old, new)
            if not para.runs:
                continue
            para.runs[0].text = new_full
            for r in list(para.runs)[1:]:
                r.text = ""
            changed = True
    return changed


def patch_simple(prs):
    by_slide = {}
    for sidx, old, new in SUBS:
        by_slide.setdefault(sidx, []).append((old, new))

    hits = {sidx: [] for sidx in by_slide}
    for sidx, edits in by_slide.items():
        slide = prs.slides[sidx - 1]
        for shape in slide.shapes:
            for old, new in edits:
                if replace_in_runs(shape, old, new):
                    hits[sidx].append(old)
    for sidx, edits in by_slide.items():
        for old, _ in edits:
            mark = "OK " if old in hits[sidx] else "MISS"
            print(f"  [{mark}] slide {sidx}: {old}")


def _set_cell_text(cell, text):
    tf = cell.text_frame
    # take first paragraph + first run; keep their formatting
    if not tf.paragraphs:
        tf.add_paragraph()
    p = tf.paragraphs[0]
    if not p.runs:
        run = p.add_run()
    else:
        run = p.runs[0]
        for extra in list(p.runs)[1:]:
            extra.text = ""
    run.text = text
    # remove extra paragraphs (rebuilds clean cell)
    for extra in list(tf.paragraphs)[1:]:
        extra._p.getparent().remove(extra._p)


def patch_table(prs):
    slide = prs.slides[25]  # slide 26 (1-based)
    table = None
    table_shape = None
    for shape in slide.shapes:
        if shape.has_table:
            table = shape.table
            table_shape = shape
            break
    if table is None:
        print("  [MISS] slide 26: no table found")
        return

    n_rows = len(table.rows)
    n_cols = len(table.columns)
    print(f"  [INFO] slide 26 table: {n_rows} rows x {n_cols} cols")

    needed_rows = 1 + len(TABLE_ROWS)  # header + 5 data
    if n_rows < needed_rows:
        print(f"  [WARN] table has {n_rows} rows, need {needed_rows}; "
              "filling what fits and noting overflow")
    if n_cols < len(TABLE_HEADER):
        print(f"  [WARN] table has {n_cols} cols, need {len(TABLE_HEADER)}; "
              "filling first {n_cols} columns")

    # Header row
    for ci, header in enumerate(TABLE_HEADER[:n_cols]):
        _set_cell_text(table.rows[0].cells[ci], header)

    # Data rows
    for ri, row_vals in enumerate(TABLE_ROWS, start=1):
        if ri >= n_rows:
            break
        for ci, val in enumerate(row_vals[:n_cols]):
            _set_cell_text(table.rows[ri].cells[ci], val)

    # Clear leftover rows
    for ri in range(needed_rows, n_rows):
        for ci in range(n_cols):
            _set_cell_text(table.rows[ri].cells[ci], "")
    print("  [OK ] slide 26: table rewritten")


def patch_approaches(prs):
    """Slide 11 lists 'Approach 1/2/3'. Add an 'Approach 4: ALIGNN-lite' note
    by appending it to the title-style box if a free shape exists; otherwise
    annotate the title."""
    slide = prs.slides[10]  # slide 11
    found = False
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for para in shape.text_frame.paragraphs:
            joined = "".join(r.text for r in para.runs) or para.text
            if joined.strip() == "Modeling: Main approaches":
                # append a small subtitle line
                p = shape.text_frame.add_paragraph()
                p.text = "+ Approach 4: ALIGNN-lite (line-graph + edge gating)"
                for r in p.runs:
                    r.font.size = Pt(14)
                    r.font.italic = True
                    r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
                found = True
                break
        if found:
            break
    print(f"  [{'OK ' if found else 'MISS'}] slide 11: Approach 4 note")


def main():
    prs = Presentation(SRC)
    print("Patching simple text substitutions...")
    patch_simple(prs)
    print("\nPatching slide-26 results table...")
    patch_table(prs)
    print("\nAdding Approach 4 note on slide 11...")
    patch_approaches(prs)
    prs.save(DST)
    print(f"\nSaved -> {DST}")


if __name__ == "__main__":
    main()
