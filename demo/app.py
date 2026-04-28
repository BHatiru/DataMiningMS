"""Streamlit live-demo: Baseline GAT  vs  Pretrained-on-MP + Fine-tuned GAT.

Left column  = Baseline GAT (trained from scratch on perovskites only)
Right column = Ours        (pretrained on Materials Project, then fine-tuned)

Run with:
    streamlit run demo/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from pymatgen.core import Structure

sys.path.insert(0, str(Path(__file__).parent))
from gat_model import load_checkpoint, predict_per_atom

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GAT Perovskite Demo — Baseline vs Pretrained+FT",
    page_icon="⚛️",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "saved_models" / "transfer_learning_gat"
SAMPLES_PATH = Path(__file__).parent / "showcase_samples.json"

# Force CPU so the demo runs anywhere (predictions are < 100 ms / structure).
DEVICE = "cpu"

CATEGORY_LABEL = {
    "showcase_win": "🏆 Showcase win — ours dominates",
    "ours_nails_it": "🎯 Both fine, ours essentially perfect",
    "honest_failure": "⚠️ Honest failure — both struggle",
}

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    base = load_checkpoint(str(CKPT_DIR / "scratch_fold0.pt"), DEVICE)
    ours = load_checkpoint(str(CKPT_DIR / "finetune_fold0.pt"), DEVICE)
    return base, ours


@st.cache_data
def load_samples():
    with open(SAMPLES_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def render_prediction_card(col, title, subtitle, pred_per_atom, true_per_atom,
                           n_sites, color):
    pred_per_cell = pred_per_atom * n_sites
    true_per_cell = true_per_atom * n_sites
    err_atom = pred_per_atom - true_per_atom
    err_cell = pred_per_cell - true_per_cell
    abs_err_atom = abs(err_atom)
    rel_err = 100 * abs_err_atom / max(abs(true_per_atom), 1e-6)

    with col:
        st.markdown(
            f"<div style='border:2px solid {color}; border-radius:10px; "
            f"padding:18px; background-color:rgba(0,0,0,0.02);'>"
            f"<h3 style='margin:0; color:{color};'>{title}</h3>"
            f"<p style='margin:4px 0 12px 0; color:#666;'>{subtitle}</p>",
            unsafe_allow_html=True,
        )
        st.metric(
            label="Predicted formation energy (eV / atom)",
            value=f"{pred_per_atom:+.4f}",
            delta=f"{err_atom:+.4f} vs truth",
            delta_color="inverse",
        )
        st.metric(
            label="Predicted (eV / unit cell)",
            value=f"{pred_per_cell:+.4f}",
            delta=f"{err_cell:+.4f} vs truth",
            delta_color="inverse",
        )
        st.markdown(
            f"<div style='font-size:0.9em; color:#555;'>"
            f"Absolute error: <b>{abs_err_atom:.4f}</b> eV/atom &nbsp;·&nbsp; "
            f"Relative error: <b>{rel_err:.1f}%</b></div></div>",
            unsafe_allow_html=True,
        )


def predict_pair(base_model, ours_model, structure):
    p_base = predict_per_atom(base_model, structure, DEVICE)
    p_ours = predict_per_atom(ours_model, structure, DEVICE)
    return p_base, p_ours


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("⚛️ Perovskite formation-energy prediction")
st.markdown(
    "**Live demo — same architecture, same fold, same input. "
    "Only difference: did we pretrain on 40 K Materials Project crystals first?**"
)

with st.spinner("Loading checkpoints (~10 s)…"):
    base_model, ours_model = load_models()
data = load_samples()
samples = data["samples"]

# --- Sidebar: project context + global stats -------------------------------
with st.sidebar:
    st.header("About the models")
    st.markdown(
        """
        Both models are the **identical** GAT architecture
        (4 layers, 8 heads, hidden=128, 462 K params) trained on the
        **same** matbench_perovskites fold-0 split.

        | | Baseline | Ours |
        |---|---|---|
        | Pretraining | none | matbench_mp_e_form (40 K crystals) |
        | Fine-tuning | from scratch | full fine-tune, lr 3e-4 |
        | Test MAE (eV/atom) | **{base:.4f}** | **{ours:.4f}** |

        Test set = **{n} held-out perovskites** (fold 0).
        """.format(
            base=data["baseline_mae_per_atom"],
            ours=data["ours_mae_per_atom"],
            n=data["n_test"],
        )
    )
    st.divider()
    st.caption(
        f"Improvement: ours is "
        f"**{(1 - data['ours_mae_per_atom']/data['baseline_mae_per_atom'])*100:.1f}%** "
        f"more accurate on average."
    )

# --- Main: sample picker ---------------------------------------------------
st.subheader("1. Pick a perovskite to predict")

mode = st.radio(
    "",
    ["Curated showcase samples", "Paste your own CIF"],
    horizontal=True,
    label_visibility="collapsed",
)

structure = None
true_per_atom = None
n_sites = None
formula = None
spacegroup = None
header_extra = ""

if mode == "Curated showcase samples":
    labels = [
        f"[{s['category'].split('_')[0].upper():8s}] {s['formula']:14s} "
        f"({s['spacegroup']}, {s['n_sites']} atoms)  —  "
        f"true {s['true_per_atom']:+.4f} eV/atom"
        for s in samples
    ]
    pick_i = st.selectbox(
        "12 pre-selected samples from the fold-0 test set",
        range(len(samples)),
        format_func=lambda i: labels[i],
    )
    s = samples[pick_i]
    structure = Structure.from_str(s["cif"], fmt="cif")
    true_per_atom = s["true_per_atom"]
    n_sites = s["n_sites"]
    formula = s["formula"]
    spacegroup = s["spacegroup"]
    header_extra = CATEGORY_LABEL[s["category"]]
else:
    cif_text = st.text_area(
        "Paste a CIF",
        height=200,
        placeholder="data_example\n_symmetry_space_group_name_H-M ...",
    )
    true_input = st.number_input(
        "Known formation energy in eV/atom (optional, leave 0 if unknown)",
        value=0.0, format="%.4f",
    )
    if cif_text.strip():
        try:
            structure = Structure.from_str(cif_text, fmt="cif")
            true_per_atom = float(true_input)
            n_sites = len(structure)
            formula = structure.composition.reduced_formula
            spacegroup = structure.get_space_group_info()[0]
        except Exception as e:
            st.error(f"Could not parse CIF: {e}")

if structure is None:
    st.info("Pick a sample above (or paste a CIF) to run a prediction.")
    st.stop()

# --- Structure summary -----------------------------------------------------
st.subheader("2. Structure")
if header_extra:
    st.markdown(f"##### {header_extra}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Formula", formula)
c2.metric("Space group", spacegroup)
c3.metric("Atoms in cell", n_sites)
c4.metric(
    "True E_form",
    f"{true_per_atom:+.4f} eV/atom" if true_per_atom else "unknown",
    f"{true_per_atom * n_sites:+.4f} eV/cell" if true_per_atom else None,
)

with st.expander("Show structure details"):
    df_sites = pd.DataFrame([
        {"#": i, "Element": str(s.specie), "x": s.frac_coords[0],
         "y": s.frac_coords[1], "z": s.frac_coords[2]}
        for i, s in enumerate(structure)
    ])
    st.dataframe(df_sites, use_container_width=True, hide_index=True)
    a, b, c = structure.lattice.abc
    al, be, ga = structure.lattice.angles
    st.caption(f"Lattice: a={a:.3f} Å, b={b:.3f} Å, c={c:.3f} Å, "
               f"α={al:.1f}°, β={be:.1f}°, γ={ga:.1f}°, "
               f"V={structure.lattice.volume:.2f} Å³")

# --- Run prediction --------------------------------------------------------
st.subheader("3. Predictions")

with st.spinner("Running both models on CPU…"):
    p_base, p_ours = predict_pair(base_model, ours_model, structure)

col_l, col_r = st.columns(2)
render_prediction_card(
    col_l,
    title="Baseline",
    subtitle="GAT trained from scratch on perovskites only",
    pred_per_atom=p_base,
    true_per_atom=true_per_atom or 0.0,
    n_sites=n_sites,
    color="#888",
)
render_prediction_card(
    col_r,
    title="Ours",
    subtitle="Pretrained on MP (40 K crystals) → fine-tuned",
    pred_per_atom=p_ours,
    true_per_atom=true_per_atom or 0.0,
    n_sites=n_sites,
    color="#1f77b4",
)

# --- Comparison chart ------------------------------------------------------
if true_per_atom is not None and abs(true_per_atom) > 1e-9:
    st.subheader("4. Side-by-side")
    chart_df = pd.DataFrame({
        "model": ["Truth", "Baseline", "Ours (pretrained + FT)"],
        "E_form (eV/atom)": [true_per_atom, p_base, p_ours],
    }).set_index("model")
    st.bar_chart(chart_df, height=260)

    base_err = abs(p_base - true_per_atom)
    ours_err = abs(p_ours - true_per_atom)
    if ours_err < base_err:
        ratio = base_err / max(ours_err, 1e-6)
        st.success(
            f"✅ Ours is **{ratio:.1f}× more accurate** on this sample "
            f"(|err| {ours_err:.4f} vs {base_err:.4f} eV/atom)."
        )
    elif ours_err > base_err * 1.05:
        st.warning(
            f"⚠️ Honest failure case — baseline happened to do better here "
            f"(|err| baseline {base_err:.4f} vs ours {ours_err:.4f} eV/atom)."
        )
    else:
        st.info("Both models are roughly equivalent on this sample.")

st.divider()
st.caption(
    "Both checkpoints loaded from `saved_models/transfer_learning_gat/`. "
    "Inference runs on CPU live, so the numbers you see are computed in real time "
    "(not pre-cached)."
)
