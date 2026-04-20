# Project Plan: SOTA Graph Models for Matbench Perovskites

## Goal
Beat our current 6% MAPE baseline using SOTA graph neural networks for crystal property prediction on `matbench_perovskites` (18,928 structures, target: formation energy eV/atom). Professor requires 2 datasets and transfer learning.

## Hardware
- GPU: RTX 5090 32GB VRAM
- RAM: 128GB
- Powerful CPU

---

## Matbench Perovskites Leaderboard (MAE eV/unit cell)

| Rank | Model | MAE | Notes |
|------|-------|-----|-------|
| 1 | coGN | 0.0269 | kgcnn library (TF/Keras backend) |
| 2 | ALIGNN | 0.0288 | DGL + PyTorch, pip installable |
| 3 | DeeperGATGNN | 0.0288 | PyTorch Geometric, GAT-based |
| 4 | coNGN | 0.0290 | kgcnn library |
| 5 | DimeNet++ | 0.0376 | kgcnn library |
| 6 | MegNet | 0.0352 | kgcnn library |
| 7 | SchNet | 0.0342 | kgcnn library |
| 8 | CGCNN v2019 | 0.0452 | PyTorch |
| - | Our GCN baseline | ~0.06 MAPE | Simple MPNN, 4 layers |

---

## Models Selected for Implementation

### 1. ALIGNN (Primary Model)
**Why:** Rank #2, pip-installable, has native fine-tuning support, well-documented, models both 2-body and 3-body interactions.

**Architecture:**
- Atomistic Line Graph Neural Network
- Node graph g: atoms as nodes, bonds as edges (within cutoff 8.0Å)
- Line graph L(g): bonds as nodes, angles as edges
- Edge-gated graph convolution on BOTH graphs simultaneously
- Captures angular/directional information (3-body interactions) that simple MPNNs miss
- CGCNN-style atom features

**Key paper:** Choudhary & DeCost, "Atomistic Line Graph Neural Network for improved materials property predictions", npj Computational Materials 7, 2021

**Installation:**
```bash
uv venv .venv --python 3.10
.venv\Scripts\activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install dgl -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
uv pip install alignn matbench jarvis-tools
```

**Training command:**
```bash
train_alignn.py --root_dir "data_dir" --config "config.json" --output_dir=output
```

**Fine-tuning (transfer learning):**
```bash
train_alignn.py --root_dir "perovskites_data" --restart_model_path "pretrained/best_model.pt" --config "config_finetune.json" --output_dir=finetuned
```

**Config hyperparameters (from matbench submission):**
- atom_features: 'cgcnn'
- batch_size: 64 (use 64, NOT 2 as in their example)
- cutoff: 8.0
- criterion: 'mse'
- epochs: 300+ (they used very few epochs in benchmark; we can do more with our GPU)

---

### 2. DeeperGATGNN (GAT-based Model)
**Why:** User is interested in Graph Attention Networks, rank #3, scalable to 30+ layers without degradation, PyTorch Geometric based.

**Architecture:**
- Global Graph Attention Neural Network
- Differentiable Group Normalization (DGN) - allows very deep networks
- Skip connections (residual)
- Can scale to 30+ graph convolution layers
- Multi-head attention mechanism on crystal graphs
- Based on MatDeepLearn framework

**Key paper:** Omee et al., "Scalable deeper graph neural networks for high-performance materials property prediction", Patterns 2022

**Installation:**
```bash
uv venv .venv --python 3.10
.venv\Scripts\activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
uv pip install torch-geometric pymatgen ase dscribe matbench
git clone https://github.com/usccolumbia/deeperGATGNN.git
cd deeperGATGNN
uv pip install -r requirements.txt
```

**Training:**
```bash
python main.py --data_path='path/to/dataset/' --run_mode='Training' --model='DEEP_GATGNN_demo' --epochs='500' --gc_count='20' --batch_size='64' --save_model='True'
```

**Cross-validation:**
```bash
python main.py --data_path='path/to/dataset/' --run_mode='CV' --model='DEEP_GATGNN_demo' --epochs='500' --gc_count='20'
```

**Key hyperparameters:**
- gc_count: 20 (number of graph convolution layers)
- batch_size: 64-128 (our GPU can handle large batches)
- epochs: 500

---

### 3. Transfer Learning Strategy

**Pretraining dataset:** `matbench_mp_e_form` (132,752 structures, formation energy)
- Same target property as perovskites (formation energy per atom)
- 7x more data than perovskites
- coGN achieves 0.0170 MAE on this dataset
- ALIGNN achieves 0.0215 MAE on this dataset

**Alternative pretraining dataset:** `matbench_mp_gap` (106,113 structures, band gap)
- Different property but related to electronic structure
- Could be used for multi-task or sequential training

**Transfer learning approaches:**

#### Approach A: ALIGNN Fine-tuning (Recommended)
1. Train ALIGNN on matbench_mp_e_form (132K structures) for 300 epochs
2. Save best_model.pt
3. Fine-tune on matbench_perovskites with `--restart_model_path`
4. Use lower learning rate (1e-4 → 1e-5) for fine-tuning
5. Fewer epochs (50-100) for fine-tuning

#### Approach B: Feature Extractor Transfer
1. Train any model on mp_e_form
2. Freeze GNN encoder layers
3. Retrain only readout/MLP head on perovskites
4. Gradually unfreeze layers (discriminative fine-tuning)

#### Approach C: Multi-task Pretraining
1. Train on both mp_e_form AND mp_gap simultaneously
2. Shared GNN backbone, separate prediction heads
3. Fine-tune the shared backbone on perovskites

**Recommended: Approach A** (simplest, ALIGNN natively supports it)

---

## Notebook Plan

### Notebook 1: `alignn_perovskites.ipynb`
**Purpose:** Train ALIGNN from scratch on perovskites with proper matbench 5-fold CV

**Cells:**
1. Install dependencies (alignn, dgl-cuda, matbench)
2. Imports
3. Load matbench_perovskites via MatbenchBenchmark API
4. Data preparation: Convert pymatgen structures to ALIGNN format (POSCAR files + id_prop.csv)
5. Config setup (JSON with proper hyperparameters)
6. Training loop with 5-fold CV (using matbench fold splits)
7. Evaluation: MAE, RMSE, MAPE, R² per fold
8. Save predictions for matbench submission format
9. Visualization: parity plot, error distribution, learning curves
10. Save artifacts: models, metrics JSON, plots

**Expected MAE:** ~0.028-0.030 (matching leaderboard ALIGNN result)

---

### Notebook 2: `deepergatgnn_perovskites.ipynb`
**Purpose:** Train DeeperGATGNN (graph attention) on perovskites

**Cells:**
1. Install dependencies (torch-geometric, pymatgen, etc.)
2. Imports
3. Load matbench_perovskites
4. Data preparation: Convert structures to DeeperGATGNN format (CIF/POSCAR + id_prop.csv)
5. Model configuration (gc_count=20, attention heads, hidden dims)
6. 5-fold CV training loop
7. Evaluation metrics
8. Attention weight visualization (which atoms/bonds get highest attention)
9. Save artifacts
10. Compare with ALIGNN results

**Expected MAE:** ~0.028-0.030

---

### Notebook 3: `transfer_learning_alignn.ipynb`
**Purpose:** Pretrain ALIGNN on mp_e_form, fine-tune on perovskites

**Cells:**
1. Install dependencies
2. Imports
3. Load matbench_mp_e_form (132K structures)
4. Prepare mp_e_form data in ALIGNN format
5. Pretrain config (larger batch, more epochs, standard LR)
6. Pretrain ALIGNN on mp_e_form (full dataset, no CV needed for pretraining)
7. Verify pretraining quality (eval on held-out mp_e_form split)
8. Load matbench_perovskites
9. Prepare perovskites data
10. Fine-tune config (lower LR, fewer epochs, restart_model_path)
11. Fine-tune with 5-fold CV on perovskites
12. Evaluation: compare pretrained+finetuned vs trained-from-scratch
13. Save all artifacts and comparison plots

**Expected MAE:** ~0.025-0.027 (should beat from-scratch due to transfer)

---

### Notebook 4: `improved_gcn_baseline.ipynb`
**Purpose:** Improve our existing simple GCN with architectural enhancements

**Enhancements over current baseline:**
- Multi-head graph attention (GAT layers instead of simple message passing)
- Edge feature processing with RBF expansion (already have this)
- Deeper network (8 layers with residual connections + group normalization)
- Global attention pooling (instead of mean pooling)
- Cosine annealing LR schedule
- Larger hidden dimension (256 instead of 128)
- Add angular features if feasible (simplified line graph)

**Cells:**
1. Imports (torch, torch_scatter, pymatgen, matbench)
2. Load data
3. Graph construction (same as current: 8.0Å cutoff, Gaussian RBF edges)
4. Enhanced model definition:
   - GATConv layers with multi-head attention
   - DGN (differentiable group normalization)
   - Skip connections from every layer
   - Global attention pooling
5. Training loop with 5-fold CV
6. Evaluation
7. Ablation: compare with/without each enhancement
8. Save artifacts

**Expected MAE:** ~0.035-0.040 (better than our current ~0.06 MAPE but likely worse than ALIGNN)

---

## Execution Order

1. **First:** Notebook 4 (improved GCN) - fastest to implement since we already have the base code
2. **Second:** Notebook 1 (ALIGNN from scratch) - pip install and configure
3. **Third:** Notebook 3 (transfer learning) - depends on successful ALIGNN training
4. **Fourth:** Notebook 2 (DeeperGATGNN) - more complex setup, good comparison point

---

## Key Dependencies Summary

| Package | Version | For |
|---------|---------|-----|
| uv | latest | Package/env management |
| alignn | latest (v2025.4.1) | ALIGNN model |
| dgl | 2.1.0 | ALIGNN graph operations |
| torch | 2.x + CUDA 12.4 | All models |
| torch-geometric | 2.x | DeeperGATGNN |
| torch-scatter | matching torch version | DeeperGATGNN, custom GCN |
| pymatgen | latest | Structure handling |
| matbench | 0.5+ | Benchmark API, fold splits |
| jarvis-tools | latest | ALIGNN data utils |

**Environment setup (shared across notebooks):**
```bash
# Install uv if not already present
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Create project venv
uv venv .venv --python 3.10
.venv\Scripts\activate

# Core ML stack
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv pip install matbench pymatgen numpy pandas scikit-learn matplotlib tqdm
```

---

## Metrics & Artifacts to Collect

For each model, save:
- `metrics_{model}_fold{i}.json`: MAE, RMSE, MAPE, SMAPE, R², max_error per fold
- `predictions_{model}_fold{i}.csv`: true vs predicted values
- `best_model_{model}_fold{i}.pt`: saved model weights
- `learning_curve_{model}_fold{i}.png`: train/val loss over epochs
- `parity_plot_{model}.png`: predicted vs actual scatter
- `error_dist_{model}.png`: error histogram
- Comparison table across all models

---

## Data Loading Pattern (All Notebooks)

```python
from matbench.bench import MatbenchBenchmark

mb = MatbenchBenchmark(autoload=False)
task = list(mb.tasks)[0]  # matbench_perovskites
task.load()

for fold_idx in range(task.folds_count):
    train_inputs, train_outputs = task.get_train_and_val_data(fold_idx)
    test_inputs, test_outputs = task.get_test_data(fold_idx, include_target=True)
    # train_inputs: pd.Series of pymatgen Structure objects
    # train_outputs: pd.Series of float (e_form)
```

---

## Transfer Learning Data Loading

```python
from matbench.bench import MatbenchBenchmark

mb = MatbenchBenchmark(autoload=False, subset=["matbench_mp_e_form"])
task = list(mb.tasks)[0]
task.load()

# Use ALL folds' training data combined for pretraining
all_structures = []
all_targets = []
for fold_idx in range(task.folds_count):
    train_in, train_out = task.get_train_and_val_data(fold_idx)
    all_structures.extend(train_in.tolist())
    all_targets.extend(train_out.tolist())
# Deduplicate if needed, or just use fold 0's full split
```

---

## Notes for Lab PC Session

- All notebooks should be **self-contained**: install deps at top, download data via API, train, save artifacts
- Use `torch.cuda.is_available()` checks and device placement
- Save models to `./saved_models/{model_name}/`
- Save metrics to `./results/{model_name}/`
- Use `tqdm` for progress bars during training
- Set random seeds for reproducibility (42)
- Use mixed precision (torch.cuda.amp) for faster training on RTX 5090
- Consider gradient accumulation if batch doesn't fit in 32GB VRAM (unlikely for these models)
- ALIGNN with batch_size=64 should easily fit in 32GB VRAM
- DeeperGATGNN with gc_count=20 and batch_size=64 should fit too

---

## Report Integration

Results from these experiments will strengthen the final report:
1. **Systematic model comparison** table (RF → simple GCN → improved GCN → ALIGNN → DeeperGATGNN → transfer ALIGNN)
2. **Transfer learning analysis**: How much does pretraining on 132K structures improve perovskites prediction?
3. **Attention visualization** from DeeperGATGNN: Which atomic interactions matter most?
4. **Architecture ablation**: Effect of angular features, depth, attention, normalization
5. **Data mining angle**: The DM technical goal is to discover which structural patterns drive formation energy prediction accuracy
