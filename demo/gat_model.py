"""GAT model + featurizer for the demo (extracted from transfer_learning_gat.ipynb).

This module is the single source of truth so the Streamlit app and the sample
curation script load checkpoints with the exact same architecture.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool
from pymatgen.core import Element

# ---------------------------------------------------------------------------
# Atomic feature table (4-d node features)
# ---------------------------------------------------------------------------
ATOMIC_PROPERTIES = {
    1:  {'valence': 1, 'radius': 0.53, 'electronegativity': 2.20},
    2:  {'valence': 0, 'radius': 0.31, 'electronegativity': 0.0},
    3:  {'valence': 1, 'radius': 1.67, 'electronegativity': 0.98},
    4:  {'valence': 2, 'radius': 1.12, 'electronegativity': 1.57},
    5:  {'valence': 3, 'radius': 0.87, 'electronegativity': 2.04},
    6:  {'valence': 4, 'radius': 0.77, 'electronegativity': 2.55},
    7:  {'valence': 5, 'radius': 0.71, 'electronegativity': 3.04},
    8:  {'valence': 6, 'radius': 0.66, 'electronegativity': 3.44},
    9:  {'valence': 7, 'radius': 0.64, 'electronegativity': 3.98},
    10: {'valence': 0, 'radius': 0.62, 'electronegativity': 0.0},
    11: {'valence': 1, 'radius': 1.86, 'electronegativity': 0.93},
    12: {'valence': 2, 'radius': 1.60, 'electronegativity': 1.31},
    13: {'valence': 3, 'radius': 1.43, 'electronegativity': 1.61},
    14: {'valence': 4, 'radius': 1.17, 'electronegativity': 1.90},
    15: {'valence': 5, 'radius': 1.10, 'electronegativity': 2.19},
    16: {'valence': 6, 'radius': 1.04, 'electronegativity': 2.58},
    17: {'valence': 7, 'radius': 0.99, 'electronegativity': 3.16},
    18: {'valence': 0, 'radius': 0.98, 'electronegativity': 0.0},
}
DEFAULT_PROPS = {'valence': 4, 'radius': 1.2, 'electronegativity': 2.0}


def get_atomic_features(z: int) -> np.ndarray:
    p = ATOMIC_PROPERTIES.get(z, DEFAULT_PROPS)
    return np.array([z, p['valence'], p['radius'], p['electronegativity']],
                    dtype=np.float32)


def gaussian_rbf(d: np.ndarray, cutoff: float = 8.0, n_bins: int = 64) -> np.ndarray:
    d = np.asarray(d, dtype=np.float32)
    centers = np.linspace(0.1, cutoff, n_bins)
    width = centers[1] - centers[0]
    return np.exp(-((d[:, None] - centers[None, :]) ** 2) /
                  (2 * width ** 2)).astype(np.float32)


def structure_to_pyg(struct, target: float = 0.0, cutoff: float = 8.0,
                     n_rbf: int = 64, max_neighbors: int = 12):
    """Convert a pymatgen Structure to a PyG Data object."""
    nbrs_all = struct.get_all_neighbors(cutoff, include_index=True)
    node_feats = np.stack(
        [get_atomic_features(Element(s.specie.symbol).Z) for s in struct]
    )
    src, dst, dists = [], [], []
    for i, neigh in enumerate(nbrs_all):
        if len(neigh) == 0:
            continue
        if len(neigh) > max_neighbors:
            neigh = sorted(neigh, key=lambda n: n[1])[:max_neighbors]
        for n in neigh:
            src.append(i); dst.append(n[2]); dists.append(n[1])
    if not src:
        return None
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.from_numpy(gaussian_rbf(np.asarray(dists), cutoff, n_rbf))
    x = torch.from_numpy(node_feats)
    y = torch.tensor([target], dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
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
            self.gat_layers.append(
                GATConv(hidden_channels, hidden_channels // num_heads,
                        heads=num_heads, edge_dim=edge_dim,
                        concat=True, add_self_loops=False, dropout=dropout)
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_channels))
        self.readout_lin1 = nn.Linear(hidden_channels, hidden_channels)
        self.readout_lin2 = nn.Linear(hidden_channels, out_channels)

    def encode(self, x, edge_index, edge_attr, batch):
        h = F.relu(self.initial_lin(x))
        for i, (gat, bn) in enumerate(zip(self.gat_layers, self.batch_norms)):
            h_prev = h
            h = gat(h, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)
            if i > 0:
                h = h + h_prev
            h = F.dropout(h, p=self.dropout, training=self.training)
        return global_mean_pool(h, batch)

    def forward(self, x, edge_index, edge_attr, batch):
        g = self.encode(x, edge_index, edge_attr, batch)
        out = F.relu(self.readout_lin1(g))
        out = F.dropout(out, p=self.dropout, training=self.training)
        return self.readout_lin2(out).squeeze(-1)


def load_checkpoint(ckpt_path: str, device: str = "cpu") -> GATPerovskiteModel:
    model = GATPerovskiteModel().to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict_per_atom(model: GATPerovskiteModel, struct, device: str = "cpu") -> float:
    """Run inference. Returns predicted formation energy in eV/atom."""
    data = structure_to_pyg(struct)
    if data is None:
        raise ValueError("Structure produced an empty graph (no neighbors within cutoff).")
    data = data.to(device)
    batch = torch.zeros(data.x.shape[0], dtype=torch.long, device=device)
    pred = model(data.x, data.edge_index, data.edge_attr, batch)
    return float(pred.item())
