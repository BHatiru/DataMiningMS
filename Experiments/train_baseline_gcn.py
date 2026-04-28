"""Baseline GCN/MPNN on matbench_perovskites with full per-epoch history.

Mirrors the simpler PerovskiteGNN architecture from `gcn_one (2).ipynb`
(SimpleMPNN layers + mean pooling) so we have a clean baseline to compare
against the ImprovedGAT. Saves per-fold history JSONs + summary + parity data.

Run:
    .venv\\Scripts\\python.exe Experiments\\train_baseline_gcn.py
"""
from pathlib import Path
import json
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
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

# -------------- graph utils --------------
def gaussian_rbf(d, cutoff=8.0, n_bins=128):
    d = np.asarray(d, dtype=np.float32)
    centers = np.linspace(0.1, cutoff, n_bins)
    width = centers[1] - centers[0]
    return np.exp(-((d[:, None] - centers[None, :]) ** 2) / (2 * width ** 2)).astype(np.float32)

def structure_to_pyg_data(struct, target, cutoff=8.0, n_rbf=128):
    neighbors = struct.get_all_neighbors(cutoff, include_index=True)
    atom_nums = [Element(site.specie.symbol).Z for site in struct]
    src, dst, dists = [], [], []
    for i, sn in enumerate(neighbors):
        for nb in sn:
            src.append(i); dst.append(nb[2]); dists.append(nb[1])
    if not dists:
        return None
    return Data(
        x=torch.LongTensor(atom_nums),
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.from_numpy(gaussian_rbf(np.array(dists), cutoff, n_rbf)),
        y=torch.tensor([target], dtype=torch.float),
    )

# -------------- baseline model --------------
class SimpleMPNNLayer(nn.Module):
    """Same message+update style used in the original gcn_one baseline."""
    def __init__(self, atom_dim, edge_dim, hidden_dim):
        super().__init__()
        self.message_net = nn.Sequential(
            nn.Linear(2 * atom_dim + edge_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update_net = nn.Sequential(
            nn.Linear(atom_dim + hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
        )

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        msg = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        msg = self.message_net(msg)
        aggr = torch.zeros(h.size(0), msg.size(1), device=h.device)
        aggr.scatter_add_(0, dst.unsqueeze(1).expand(-1, msg.size(1)), msg)
        return self.update_net(torch.cat([h, aggr], dim=-1))


class BaselineGCN(nn.Module):
    def __init__(self, atom_fea_dim=92, edge_fea_dim=128, hidden_dim=128, n_layers=4):
        super().__init__()
        self.atom_embed = nn.Embedding(100, atom_fea_dim)
        self.convs = nn.ModuleList([
            SimpleMPNNLayer(atom_fea_dim if i == 0 else hidden_dim, edge_fea_dim, hidden_dim)
            for i in range(n_layers)
        ])
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data):
        h = self.atom_embed(data.x)
        for i, conv in enumerate(self.convs):
            h_new = conv(h, data.edge_index, data.edge_attr)
            h = h + h_new if i > 0 else h_new
        g = global_mean_pool(h, data.batch)
        return self.readout(g).squeeze(-1)

# -------------- metrics + train/eval --------------
def metrics(t, p):
    return {
        "MAE": float(mean_absolute_error(t, p)),
        "RMSE": float(np.sqrt(mean_squared_error(t, p))),
        "R2": float(r2_score(t, p)),
        "SMAPE": float(np.mean(2 * np.abs(t - p) / (np.abs(t) + np.abs(p) + 1e-8)) * 100),
        "MaxError": float(np.max(np.abs(t - p))),
    }

def train_epoch(model, loader, opt, crit):
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(batch), batch.y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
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

# -------------- main --------------
def main():
    out_dir = Path(__file__).resolve().parents[1] / "results" / "baseline_gcn"
    model_dir = Path(__file__).resolve().parents[1] / "saved_models" / "baseline_gcn"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    mb = MatbenchBenchmark(autoload=False, subset=["matbench_perovskites"])
    task = list(mb.tasks)[0]
    task.load()

    BATCH = 64; EPOCHS = 100; PATIENCE = 20; LR = 3e-4; WD = 1e-4

    all_metrics, all_preds, all_hist = [], {}, {}
    for fold in task.folds:
        print(f"\n{'='*60}\nFOLD {fold + 1}/{len(task.folds)}\n{'='*60}")
        tr_in, tr_out = task.get_train_and_val_data(fold)
        te_in, te_out = task.get_test_data(fold, include_target=True)

        train_data = [d for d in (structure_to_pyg_data(s, t)
                                  for s, t in tqdm(zip(tr_in, tr_out), total=len(tr_in), desc="Train"))
                      if d is not None]
        test_data = [d for d in (structure_to_pyg_data(s, t)
                                 for s, t in tqdm(zip(te_in, te_out), total=len(te_in), desc="Test"))
                     if d is not None]
        tr_split, va_split = train_test_split(train_data, test_size=0.1, random_state=42)
        eval_subset = tr_split[:min(512, len(tr_split))]

        tr_loader = DataLoader(tr_split, batch_size=BATCH, shuffle=True)
        eval_tr_loader = DataLoader(eval_subset, batch_size=BATCH)
        va_loader = DataLoader(va_split, batch_size=BATCH)
        te_loader = DataLoader(test_data, batch_size=BATCH)

        model = BaselineGCN().to(DEVICE)
        opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10)
        crit = nn.MSELoss()

        hist = {"epoch": [], "train_loss": [], "train_mae": [],
                "val_mae": [], "val_rmse": [], "val_r2": [], "val_smape": [], "lr": []}
        best, best_ep, patience = float("inf"), 0, 0
        for ep in range(1, EPOCHS + 1):
            tl = train_epoch(model, tr_loader, opt, crit)
            tp, tt = evaluate(model, eval_tr_loader)
            tmae = float(np.mean(np.abs(tt - tp)))
            vp, vt = evaluate(model, va_loader)
            vm = metrics(vt, vp)
            sched.step(vm["MAE"])
            for k, v in zip(["epoch", "train_loss", "train_mae", "val_mae",
                              "val_rmse", "val_r2", "val_smape", "lr"],
                            [ep, tl, tmae, vm["MAE"], vm["RMSE"], vm["R2"], vm["SMAPE"],
                             opt.param_groups[0]["lr"]]):
                hist[k].append(float(v))
            if ep % 5 == 0 or ep == 1:
                print(f"Epoch {ep:3d} | loss {tl:.5f} | train MAE {tmae:.4f} | "
                      f"val MAE {vm['MAE']:.4f} | val SMAPE {vm['SMAPE']:.2f}% | "
                      f"lr {opt.param_groups[0]['lr']:.2e}")
            if vm["MAE"] < best:
                best, best_ep, patience = vm["MAE"], ep, 0
                torch.save(model.state_dict(), model_dir / f"best_fold{fold}.pt")
            else:
                patience += 1
                if patience >= PATIENCE:
                    print(f"Early stop @ epoch {ep} (best {best_ep}, val MAE {best:.4f})")
                    break

        hist["best_epoch"] = best_ep
        hist["best_val_mae"] = float(best)
        with open(out_dir / f"history_fold{fold}.json", "w") as f:
            json.dump(hist, f, indent=2)
        all_hist[fold] = hist

        model.load_state_dict(torch.load(model_dir / f"best_fold{fold}.pt"))
        tp, tt = evaluate(model, te_loader)
        m = metrics(tt, tp)
        print(f"Fold {fold + 1} test:", m)
        all_metrics.append(m)
        all_preds[fold] = {"pred": tp.tolist(), "true": tt.tolist()}
        with open(out_dir / f"metrics_fold{fold}.json", "w") as f:
            json.dump(m, f, indent=2)

    keys = list(all_metrics[0])
    summary = {
        "model": "BaselineGCN (SimpleMPNN, mean pool)",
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

    print("\n=== BASELINE GCN — 5-fold ===")
    for k, v in summary["mean_metrics"].items():
        print(f"  {k}: {v['mean']:.4f} ± {v['std']:.4f}")

if __name__ == "__main__":
    main()
