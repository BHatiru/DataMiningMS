"""Inference-time benchmark for the four GNN models we trained.

Loads each model's fold-0 checkpoint, builds the matbench fold-0 test set in
the format that model expects, and times forward passes over the full set in
a fixed batch size. Reports parameter count, model file size, single-graph
latency, batch throughput, and re-confirms test MAE.

Run:
    .venv\\Scripts\\python.exe Experiments\\benchmark_efficiency.py

Outputs:
    results/efficiency/benchmark.json
"""
from __future__ import annotations
import json, time, warnings, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_absolute_error
from pymatgen.core import Element
from matbench.bench import MatbenchBenchmark
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Experiments"))

# Re-use the production model definitions for two of our four models.
from train_baseline_gcn import (BaselineGCN, structure_to_pyg_data as bgcn_struct)  # noqa: E402
from train_alignn_lite import (ALIGNNLite, structure_to_alignn_data, _to_alignn_data)  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
torch.manual_seed(42)
np.random.seed(42)
# Batch=64 matches the Improved GAT's original training/eval batch (its
# GlobalAttentionPooling softmaxes across all batched nodes, so predictions
# are batch-size dependent). The other three models are batch invariant.
BATCH = 64


# ---------------------------------------------------------------------------
# Inline copies of the two notebook-defined models so we don't have to import
# from .ipynb files. Architectures match those in
#   Experiments/improved_gcn_gat.ipynb     and
#   Experiments/transfer_learning_gat.ipynb
# verbatim.
class GlobalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, batch):
        gate = self.gate_nn(x)
        gate = torch.softmax(gate, dim=0)
        bsz = int(batch.max().item()) + 1
        out = torch.zeros(bsz, x.size(1), device=x.device)
        out.scatter_add_(0, batch.unsqueeze(1).expand(-1, x.size(1)), x * gate)
        return out


class ImprovedGATModel(nn.Module):
    def __init__(self, atom_fea_dim=92, edge_fea_dim=128, hidden_dim=256,
                 n_layers=8, n_heads=4, dropout=0.1, num_groups=8):
        super().__init__()
        self.atom_embed = nn.Embedding(100, atom_fea_dim)
        self.edge_proj = nn.Linear(edge_fea_dim, hidden_dim)
        self.input_proj = nn.Linear(atom_fea_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(GATConv(hidden_dim, hidden_dim // n_heads,
                                      heads=n_heads, edge_dim=hidden_dim,
                                      dropout=dropout, concat=True))
            self.norms.append(nn.GroupNorm(num_groups, hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.pool = GlobalAttentionPooling(hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data):
        h = self.atom_embed(data.x)
        h = self.input_proj(h)
        edge_attr = self.edge_proj(data.edge_attr)
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            h_new = conv(h, data.edge_index, edge_attr=edge_attr)
            h_new = norm(h_new)
            h_new = F.silu(h_new)
            h_new = self.dropout(h_new)
            h = h + h_new if i > 0 else h_new
        g = self.pool(h, data.batch)
        return self.readout(g).squeeze(-1)


class GATPerovskiteModel(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=128, out_channels=1,
                 num_layers=4, num_heads=8, dropout=0.2, edge_dim=64):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.dropout = dropout
        self.initial_lin = nn.Linear(in_channels, hidden_channels)
        self.gat_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.gat_layers.append(GATConv(hidden_channels,
                                            hidden_channels // num_heads,
                                            heads=num_heads, edge_dim=edge_dim,
                                            concat=True, add_self_loops=False,
                                            dropout=dropout))
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        self.readout_lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.readout_lin2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, data):
        # The original notebook calls model(x, edge_index, edge_attr, batch),
        # so we accept a PyG Data and unpack here.
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch
        h = F.relu(self.initial_lin(x))
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.batch_norms)):
            h_prev = h
            h = gat(h, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)
            if i > 0:
                h = h + h_prev
            h = F.dropout(h, p=self.dropout, training=self.training)
        g = global_mean_pool(h, batch)
        out = F.relu(self.readout_lin1(g))
        out = F.dropout(out, p=self.dropout, training=self.training)
        return self.readout_lin2(out).squeeze(-1)


# ---------------------------------------------------------------------------
# Per-model graph builders (each model trained on slightly different inputs)
ATOMIC_PROPERTIES = {
    1:{'valence':1,'radius':0.53,'electronegativity':2.20},
    2:{'valence':0,'radius':0.31,'electronegativity':0.0},
    3:{'valence':1,'radius':1.67,'electronegativity':0.98},
    4:{'valence':2,'radius':1.12,'electronegativity':1.57},
    5:{'valence':3,'radius':0.87,'electronegativity':2.04},
    6:{'valence':4,'radius':0.77,'electronegativity':2.55},
    7:{'valence':5,'radius':0.71,'electronegativity':3.04},
    8:{'valence':6,'radius':0.66,'electronegativity':3.44},
    9:{'valence':7,'radius':0.64,'electronegativity':3.98},
   10:{'valence':0,'radius':0.62,'electronegativity':0.0},
   11:{'valence':1,'radius':1.86,'electronegativity':0.93},
   12:{'valence':2,'radius':1.60,'electronegativity':1.31},
   13:{'valence':3,'radius':1.43,'electronegativity':1.61},
   14:{'valence':4,'radius':1.17,'electronegativity':1.90},
   15:{'valence':5,'radius':1.10,'electronegativity':2.19},
   16:{'valence':6,'radius':1.04,'electronegativity':2.58},
   17:{'valence':7,'radius':0.99,'electronegativity':3.16},
   18:{'valence':0,'radius':0.98,'electronegativity':0.0},
}
DEFAULT_PROPS = {'valence':4,'radius':1.2,'electronegativity':2.0}


def _atom_feats_4d(z):
    p = ATOMIC_PROPERTIES.get(z, DEFAULT_PROPS)
    return np.array([z, p['valence'], p['radius'], p['electronegativity']],
                    dtype=np.float32)


def _gaussian_rbf(d, cutoff, n_bins):
    d = np.asarray(d, dtype=np.float32)
    centers = np.linspace(0.1, cutoff, n_bins)
    width = centers[1] - centers[0]
    return np.exp(-((d[:, None] - centers[None, :]) ** 2) / (2 * width ** 2)).astype(np.float32)


def struct_to_tlgat(struct, target, cutoff=8.0, n_rbf=64, max_neighbors=12):
    nbrs = struct.get_all_neighbors(cutoff, include_index=True)
    node_feats = np.stack([_atom_feats_4d(Element(s.specie.symbol).Z) for s in struct])
    src, dst, dists = [], [], []
    for i, ng in enumerate(nbrs):
        if not ng:
            continue
        if len(ng) > max_neighbors:
            ng = sorted(ng, key=lambda n: n[1])[:max_neighbors]
        for n in ng:
            src.append(i); dst.append(n[2]); dists.append(n[1])
    if not src:
        return None
    return Data(x=torch.from_numpy(node_feats),
                edge_index=torch.tensor([src, dst], dtype=torch.long),
                edge_attr=torch.from_numpy(_gaussian_rbf(np.asarray(dists), cutoff, n_rbf)),
                y=torch.tensor([target], dtype=torch.float))


# improved_gat uses the same construction as baseline_gcn (n_rbf=128 cutoff=8)
struct_to_improved = bgcn_struct


# ---------------------------------------------------------------------------
def time_inference(model, loader, n_warmup=2):
    """Returns (preds, targets, total_seconds_excl_warmup)."""
    model.eval()
    preds, tgts = [], []
    # warm-up
    iter_loader = iter(loader)
    with torch.no_grad():
        for _ in range(min(n_warmup, len(loader))):
            try:
                b = next(iter_loader).to(DEVICE)
                _ = model(b)
            except StopIteration:
                break
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            out = model(batch)
            preds.extend(out.cpu().numpy().tolist())
            tgts.extend(batch.y.cpu().numpy().tolist())
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return np.array(preds), np.array(tgts), time.perf_counter() - t0


def benchmark_one(name, model, ckpt_path, dataset, n_params, target_in_per_atom):
    print(f"\n--- {name} ---")
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.to(DEVICE).eval()

    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False)
    # run twice; report the faster of two passes (more stable)
    runs = []
    for _ in range(2):
        preds, tgts, dt = time_inference(model, loader)
        runs.append(dt)
    dt = min(runs)
    if target_in_per_atom:
        # Model predicts per-atom; target tensor was loaded as per-cell.
        # All matbench_perovskites cells have 5 sites, so preds * 5 = per-cell.
        preds_eval = preds * 5.0
        tgts_eval  = tgts
    else:
        preds_eval = preds
        tgts_eval  = tgts
    mae = float(mean_absolute_error(tgts_eval, preds_eval))
    n = len(dataset)
    out = {
        "name": name,
        "n_params": int(n_params),
        "checkpoint_size_mb": round(Path(ckpt_path).stat().st_size / 1e6, 3),
        "n_test_graphs": int(n),
        "batch_size": BATCH,
        "wall_seconds": round(dt, 4),
        "throughput_graphs_per_s": round(n / dt, 2),
        "latency_ms_per_graph": round(1000 * dt / n, 4),
        "test_MAE_per_cell": round(mae, 5),
    }
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


# ---------------------------------------------------------------------------
def main():
    print("Loading matbench_perovskites fold 0 test set...")
    mb = MatbenchBenchmark(autoload=False, subset=["matbench_perovskites"])
    task = list(mb.tasks)[0]; task.load()
    te_in, te_out = task.get_test_data(0, include_target=True)

    print("Building per-model graph datasets...")
    ds_default = []   # used by baseline_gcn + improved_gat (n_rbf=128)
    ds_alignn  = []
    ds_tlgat   = []
    for s, t in tqdm(zip(te_in, te_out), total=len(te_in)):
        d1 = bgcn_struct(s, t)
        if d1 is not None:
            ds_default.append(d1)
        d2 = structure_to_alignn_data(s, t)
        if d2 is not None:
            ds_alignn.append(_to_alignn_data(d2))
        d3 = struct_to_tlgat(s, t)
        if d3 is not None:
            ds_tlgat.append(d3)
    print(f"  default n={len(ds_default)}  alignn n={len(ds_alignn)}  tlgat n={len(ds_tlgat)}")

    cfgs = [
        ("Baseline GCN",
         BaselineGCN(),
         ROOT / "saved_models" / "baseline_gcn" / "best_fold0.pt",
         ds_default, False),
        ("Improved GAT",
         ImprovedGATModel(),
         ROOT / "saved_models" / "improved_gat" / "best_model_fold0.pt",
         ds_default, False),
        ("ALIGNN-lite",
         ALIGNNLite(hidden_dim=128, n_blocks=4),
         ROOT / "saved_models" / "alignn_lite" / "best_fold0.pt",
         ds_alignn, False),
        ("TL-GAT (fully fine-tuned)",
         GATPerovskiteModel(),
         ROOT / "saved_models" / "transfer_learning_gat" / "finetune_fold0.pt",
         ds_tlgat, True),  # trained per-atom
    ]

    results = []
    for name, model, ckpt, ds, per_atom in cfgs:
        n_params = sum(p.numel() for p in model.parameters())
        results.append(benchmark_one(name, model, ckpt, ds, n_params, per_atom))

    out_dir = ROOT / "results" / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "benchmark.json", "w") as f:
        json.dump({"device": str(DEVICE), "batch_size": BATCH,
                   "matbench_subset": "matbench_perovskites", "fold": 0,
                   "results": results}, f, indent=2)
    print(f"\nSaved -> {out_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()
