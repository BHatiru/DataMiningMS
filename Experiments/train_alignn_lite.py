"""ALIGNN-lite on matbench_perovskites — PyG implementation, full per-epoch logging.

Implements the core ALIGNN idea (Choudhary & DeCost, npj Comput. Mater. 2021):
two coupled graphs — atomic graph g and line graph L(g) — with EdgeGatedGraphConv
blocks alternating angle (line) and bond (atom) updates so angular information
propagates into atom features.

Differences from the official `alignn` package:
- Pure PyTorch / PyG (no DGL — avoids Windows/Blackwell DGL DLL issues).
- 4 ALIGNN blocks (paper: 4 + 4 plain GCN, the plain block is mostly a no-op on
  this size of dataset).
- Single fold by default for a fast result; pass --folds=5 for full CV.

Run:
    .venv\\Scripts\\python.exe Experiments\\train_alignn_lite.py
    .venv\\Scripts\\python.exe Experiments\\train_alignn_lite.py --folds 5
"""
from __future__ import annotations
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import scatter
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pymatgen.core import Element
from matbench.bench import MatbenchBenchmark
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ---------------------------------------------------------------------------
# RBF expansions
def _rbf(values: np.ndarray, vmin: float, vmax: float, n_bins: int) -> np.ndarray:
    centers = np.linspace(vmin, vmax, n_bins, dtype=np.float32)
    width = (vmax - vmin) / (n_bins - 1)
    return np.exp(-((values[:, None] - centers[None, :]) ** 2) / (2 * width ** 2)).astype(np.float32)


# ---------------------------------------------------------------------------
# Build the (atom graph, line graph) pair for one Structure.
def structure_to_alignn_data(struct, target, cutoff=8.0, max_neighbors=12,
                              n_dist_rbf=80, n_angle_rbf=40):
    """Returns a single PyG Data object with both graphs packed in.

    Fields:
        x          [N]                    atomic numbers (LongTensor)
        edge_index [2, E]                 atom-graph edges (directed)
        edge_attr  [E, n_dist_rbf]        RBF(distance)
        line_edge_index [2, T]            line-graph edges  (k-th edge connects
                                          two atom-edges that share an atom)
        line_edge_attr  [T, n_angle_rbf]  RBF(cos(angle)) of the bond pair
        y          [1]                    formation energy
        num_edges  scalar                 # atom-graph edges (== n nodes in L(g))
    """
    nbrs = struct.get_all_neighbors(cutoff, include_index=True)
    atom_nums = np.array([Element(s.specie.symbol).Z for s in struct], dtype=np.int64)

    # 1) Atom-graph edges: keep up to `max_neighbors` nearest per atom,
    # store the unit vector from i->j so we can compute angles later.
    src, dst, dists, vecs = [], [], [], []
    for i, sn in enumerate(nbrs):
        if not sn:
            continue
        sn_sorted = sorted(sn, key=lambda nb: nb[1])[:max_neighbors]
        ri = struct[i].coords
        for nb in sn_sorted:
            j = nb[2]; d = float(nb[1])
            rj = nb[0].coords  # already in cartesian, accounts for periodic image
            v = rj - ri
            n = np.linalg.norm(v)
            if n < 1e-6:
                continue
            src.append(i); dst.append(j); dists.append(d); vecs.append(v / n)
    if not src:
        return None

    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    dists = np.asarray(dists, dtype=np.float32)
    vecs = np.asarray(vecs, dtype=np.float32)        # [E, 3]
    edge_attr = _rbf(dists, 0.0, cutoff, n_dist_rbf)

    # 2) Line graph: for every pair of atom-edges (a -> i), (i -> b) sharing
    # the dst node `i` of the first edge with the src node of the second,
    # add a line-graph edge so we can update edge features using bond angles.
    # Group edge ids by their source node.
    n_edges = len(src)
    by_src = [[] for _ in range(len(struct))]
    for e_id, s_node in enumerate(src):
        by_src[int(s_node)].append(e_id)

    le_src, le_dst, le_attr = [], [], []
    for e1 in range(n_edges):
        i = int(dst[e1])
        v1 = vecs[e1]
        for e2 in by_src[i]:
            if e2 == e1:
                continue
            v2 = vecs[e2]
            cos_t = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            le_src.append(e1); le_dst.append(e2); le_attr.append(cos_t)
    if not le_src:
        # degenerate: no bond shares an atom (shouldn't happen for perovskites)
        line_edge_index = np.zeros((2, 0), dtype=np.int64)
        line_edge_attr = np.zeros((0, n_angle_rbf), dtype=np.float32)
    else:
        line_edge_index = np.stack([np.asarray(le_src, np.int64),
                                     np.asarray(le_dst, np.int64)], 0)
        line_edge_attr = _rbf(np.asarray(le_attr, dtype=np.float32),
                              -1.0, 1.0, n_angle_rbf)

    return Data(
        x=torch.from_numpy(atom_nums),
        edge_index=torch.from_numpy(np.stack([src, dst], 0)),
        edge_attr=torch.from_numpy(edge_attr),
        line_edge_index=torch.from_numpy(line_edge_index),
        line_edge_attr=torch.from_numpy(line_edge_attr),
        y=torch.tensor([target], dtype=torch.float),
        num_edges_g=torch.tensor([n_edges], dtype=torch.long),
    )


# Custom batching: PyG by default does NOT increment line_edge_index by the
# number of edges (which is the # nodes in L(g)). We need a small wrapper.
class ALIGNNData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "edge_index":
            return self.x.size(0)
        if key == "line_edge_index":
            return self.edge_index.size(1)
        return super().__inc__(key, value, *args, **kwargs)


def _to_alignn_data(d: Data) -> ALIGNNData:
    return ALIGNNData(**{k: v for k, v in d})


# ---------------------------------------------------------------------------
# EdgeGatedGraphConv (Bresson & Laurent 2017 / Joshi 2019), used in ALIGNN.
# Updates node features given edge features via a sigmoid-gated message:
#   m_ij = sigma(A x_i + B x_j + C e_ij)              (gated edge feature)
#   h_i' = h_i + ReLU( D x_i + sum_j  m_ij * (E x_j) / (sum_j m_ij + eps) )
# Also returns updated edge features (residual): e_ij' = e_ij + sigma(linear(...)).
class EdgeGatedGraphConv(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.lin_src = nn.Linear(hidden_dim, hidden_dim)
        self.lin_dst = nn.Linear(hidden_dim, hidden_dim)
        self.lin_edge = nn.Linear(hidden_dim, hidden_dim)
        self.lin_self = nn.Linear(hidden_dim, hidden_dim)
        self.lin_msg = nn.Linear(hidden_dim, hidden_dim)
        self.bn_node = nn.BatchNorm1d(hidden_dim)
        self.bn_edge = nn.BatchNorm1d(hidden_dim)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        # gate: combine src/dst node info with current edge feature
        gate_input = self.lin_src(x[src]) + self.lin_dst(x[dst]) + self.lin_edge(edge_attr)
        e_new = edge_attr + F.silu(self.bn_edge(gate_input))
        gate = torch.sigmoid(e_new)
        # message: gated transformed neighbour features
        msg = gate * self.lin_msg(x[src])
        # normalise by the sum of gates per receiver
        gate_sum = scatter(gate, dst, dim=0, dim_size=x.size(0), reduce="sum") + 1e-6
        agg = scatter(msg, dst, dim=0, dim_size=x.size(0), reduce="sum") / gate_sum
        x_new = x + F.silu(self.bn_node(self.lin_self(x) + agg))
        return x_new, e_new


# An ALIGNN block: angle (line-graph) conv on bond features, then bond
# (atom-graph) conv on atom features.
class ALIGNNBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.angle_conv = EdgeGatedGraphConv(hidden_dim)  # operates on L(g)
        self.atom_conv = EdgeGatedGraphConv(hidden_dim)   # operates on g

    def forward(self, x, edge_index, edge_attr,
                line_edge_index, line_edge_attr):
        # 1) Update bond (= line-graph node) features using angle features.
        edge_attr, line_edge_attr = self.angle_conv(
            edge_attr, line_edge_index, line_edge_attr
        )
        # 2) Update atom features using the now angle-aware bond features.
        x, edge_attr = self.atom_conv(x, edge_index, edge_attr)
        return x, edge_attr, line_edge_attr


class ALIGNNLite(nn.Module):
    def __init__(self, hidden_dim=128, n_blocks=4,
                 n_dist_rbf=80, n_angle_rbf=40, max_z=100):
        super().__init__()
        self.atom_embed = nn.Embedding(max_z, hidden_dim)
        self.edge_embed = nn.Sequential(
            nn.Linear(n_dist_rbf, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.angle_embed = nn.Sequential(
            nn.Linear(n_angle_rbf, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList([ALIGNNBlock(hidden_dim) for _ in range(n_blocks)])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data):
        x = self.atom_embed(data.x)
        e = self.edge_embed(data.edge_attr)
        a = self.angle_embed(data.line_edge_attr) if data.line_edge_attr.numel() else \
            torch.zeros(0, x.size(1), device=x.device)
        for block in self.blocks:
            x, e, a = block(x, data.edge_index, e, data.line_edge_index, a)
        g = global_mean_pool(x, data.batch)
        return self.readout(g).squeeze(-1)


# ---------------------------------------------------------------------------
def metrics(t, p):
    return {
        "MAE": float(mean_absolute_error(t, p)),
        "RMSE": float(np.sqrt(mean_squared_error(t, p))),
        "R2": float(r2_score(t, p)),
        "SMAPE": float(np.mean(2 * np.abs(t - p) / (np.abs(t) + np.abs(p) + 1e-8)) * 100),
        "MaxError": float(np.max(np.abs(t - p))),
    }


def train_epoch(model, loader, opt, sched, crit):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(batch), batch.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        total += loss.item() * batch.num_graphs
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ps, ts = [], []
    for b in loader:
        b = b.to(DEVICE)
        ps.extend(model(b).cpu().numpy().tolist())
        ts.extend(b.y.cpu().numpy().tolist())
    return np.array(ps), np.array(ts)


# ---------------------------------------------------------------------------
def run_fold(fold_idx, task, out_dir, model_dir, hp):
    print(f"\n{'='*60}\nFOLD {fold_idx + 1}\n{'='*60}")
    tr_in, tr_out = task.get_train_and_val_data(fold_idx)
    te_in, te_out = task.get_test_data(fold_idx, include_target=True)

    print("Building train graphs...")
    train_data = [_to_alignn_data(d) for d in
                  (structure_to_alignn_data(s, t)
                   for s, t in tqdm(zip(tr_in, tr_out), total=len(tr_in)))
                  if d is not None]
    print("Building test graphs...")
    test_data = [_to_alignn_data(d) for d in
                 (structure_to_alignn_data(s, t)
                  for s, t in tqdm(zip(te_in, te_out), total=len(te_in)))
                 if d is not None]

    tr_split, va_split = train_test_split(train_data, test_size=0.1, random_state=42)
    eval_subset = tr_split[:min(512, len(tr_split))]

    tr_loader = DataLoader(tr_split, batch_size=hp["batch"], shuffle=True)
    eval_tr_loader = DataLoader(eval_subset, batch_size=hp["batch"])
    va_loader = DataLoader(va_split, batch_size=hp["batch"])
    te_loader = DataLoader(test_data, batch_size=hp["batch"])

    model = ALIGNNLite(
        hidden_dim=hp["hidden"], n_blocks=hp["n_blocks"],
    ).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    opt = AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    total_steps = len(tr_loader) * hp["epochs"]
    sched = OneCycleLR(opt, max_lr=hp["lr"], total_steps=total_steps,
                       pct_start=0.1, anneal_strategy="cos")
    crit = nn.SmoothL1Loss(beta=0.1)

    hist = {"epoch": [], "train_loss": [], "train_mae": [],
            "val_mae": [], "val_rmse": [], "val_r2": [], "val_smape": [], "lr": []}
    best, best_ep, patience_ct = float("inf"), 0, 0
    for ep in range(1, hp["epochs"] + 1):
        tl = train_epoch(model, tr_loader, opt, sched, crit)
        tp, tt = evaluate(model, eval_tr_loader)
        tmae = float(np.mean(np.abs(tt - tp)))
        vp, vt = evaluate(model, va_loader)
        vm = metrics(vt, vp)
        for k, v in zip(["epoch", "train_loss", "train_mae", "val_mae",
                          "val_rmse", "val_r2", "val_smape", "lr"],
                        [ep, tl, tmae, vm["MAE"], vm["RMSE"], vm["R2"],
                         vm["SMAPE"], opt.param_groups[0]["lr"]]):
            hist[k].append(float(v))
        if ep == 1 or ep % 5 == 0:
            print(f"Epoch {ep:3d} | loss {tl:.5f} | train MAE {tmae:.4f} | "
                  f"val MAE {vm['MAE']:.4f} | val SMAPE {vm['SMAPE']:.2f}% | "
                  f"lr {opt.param_groups[0]['lr']:.2e}")
        if vm["MAE"] < best:
            best, best_ep, patience_ct = vm["MAE"], ep, 0
            torch.save(model.state_dict(), model_dir / f"best_fold{fold_idx}.pt")
        else:
            patience_ct += 1
            if patience_ct >= hp["patience"]:
                print(f"Early stop @ epoch {ep} (best {best_ep}, val MAE {best:.4f})")
                break

    hist["best_epoch"] = best_ep
    hist["best_val_mae"] = float(best)
    with open(out_dir / f"history_fold{fold_idx}.json", "w") as f:
        json.dump(hist, f, indent=2)

    model.load_state_dict(torch.load(model_dir / f"best_fold{fold_idx}.pt"))
    tp, tt = evaluate(model, te_loader)
    m = metrics(tt, tp)
    print(f"Fold {fold_idx + 1} test:", m)
    with open(out_dir / f"metrics_fold{fold_idx}.json", "w") as f:
        json.dump(m, f, indent=2)
    return m, hist, {"pred": tp.tolist(), "true": tt.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=1,
                        help="Number of matbench folds to run (default 1).")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--n_blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()

    hp = vars(args)
    out_dir = Path(__file__).resolve().parents[1] / "results" / "alignn_lite"
    model_dir = Path(__file__).resolve().parents[1] / "saved_models" / "alignn_lite"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    mb = MatbenchBenchmark(autoload=False, subset=["matbench_perovskites"])
    task = list(mb.tasks)[0]
    task.load()

    folds_to_run = list(task.folds)[: args.folds]
    all_metrics, all_hist, all_preds = [], {}, {}
    for fi in folds_to_run:
        m, h, p = run_fold(fi, task, out_dir, model_dir, hp)
        all_metrics.append(m); all_hist[fi] = h; all_preds[fi] = p

    keys = list(all_metrics[0])
    summary = {
        "model": "ALIGNN-lite (PyG, 4 ALIGNN blocks, hidden=128)",
        "hyperparams": hp,
        "folds": all_metrics,
        "mean_metrics": {k: {"mean": float(np.mean([m[k] for m in all_metrics])),
                              "std":  float(np.std([m[k] for m in all_metrics]))} for k in keys},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "all_histories.json", "w") as f:
        json.dump({str(k): v for k, v in all_hist.items()}, f, indent=2)
    with open(out_dir / "predictions.json", "w") as f:
        json.dump({str(k): v for k, v in all_preds.items()}, f, indent=2)

    print(f"\n=== ALIGNN-lite — {len(all_metrics)} fold(s) ===")
    for k, v in summary["mean_metrics"].items():
        print(f"  {k}: {v['mean']:.4f} ± {v['std']:.4f}")


if __name__ == "__main__":
    main()
