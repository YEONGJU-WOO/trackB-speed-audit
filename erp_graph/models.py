"""Models: FCN baseline (PyTorch port of the Rehab-Pile FCN), the phase
coordination graph network (PCG-Net), and their fusion (backbone + module)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k):
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding="same"), nn.BatchNorm1d(cout), nn.ReLU())


def conv_gn(cin, cout, k, groups=8):
    """Conv + GroupNorm + ReLU. PCG-Net uses GroupNorm instead of BatchNorm:
    its node/edge encoders see B*n or B*P correlated rows per batch, and with
    BatchNorm the eval-mode running statistics drifted away from the batch
    statistics (train MAE 4 in train mode vs 66 in eval mode in the pilot)."""
    g = groups if cout % groups == 0 else 1
    return nn.Sequential(nn.Conv1d(cin, cout, k, padding="same"), nn.GroupNorm(g, cout), nn.ReLU())


class FCN(nn.Module):
    """Wang et al. 2017 FCN as used by Rehab-Pile (aeon FCNClassifier defaults:
    filters 128/256/128, kernels 8/5/3, BN + ReLU, global average pooling).
    Input: (B, J*D, T) min-max normalised coordinates."""

    def __init__(self, in_ch: int, n_out: int, filters=(128, 256, 128), kernels=(8, 5, 3)):
        super().__init__()
        layers, c = [], in_ch
        for f, k in zip(filters, kernels):
            layers.append(conv_bn(c, f, k))
            c = f
        self.body = nn.Sequential(*layers)
        self.dim = c
        self.head = nn.Linear(c, n_out)

    def embed(self, x):
        return self.body(x).mean(-1)

    def forward(self, batch):
        return self.head(self.embed(batch["raw"])), {}


class PCGNet(nn.Module):
    """Phase Coordination Graph network.

    * node encoder: shared temporal CNN over each angle node's
      [x_n, v_n, cos phi, sin phi, r];
    * edge encoder: shared temporal CNN over each pair's ERP
      [cos d_phi, sin d_phi, d_r]  -> per-sample edge gate a_ij in (0,1)
      (a learned, sample-specific coordination adjacency) and edge embedding;
    * message passing over nodes with the gated adjacency;
    * readout: node mean + attention pooling over edges.
    The edge gates and attention weights are returned for interpretation.
    """

    def __init__(self, n_nodes: int, pairs: torch.Tensor, n_out: int, hidden: int = 64,
                 edge_hidden: int = 32, layers: int = 2, kernel: int = 7,
                 edge_feats=(0, 1, 2), use_edges: bool = True, dropout: float = 0.2):
        super().__init__()
        self.n, self.use_edges = n_nodes, use_edges
        self.register_buffer("pairs", pairs.long())
        self.register_buffer("edge_feats", torch.tensor(list(edge_feats), dtype=torch.long))
        self.node_enc = nn.Sequential(conv_gn(5, hidden, kernel), conv_gn(hidden, hidden, kernel))
        if use_edges:
            self.edge_enc = nn.Sequential(conv_gn(len(edge_feats), edge_hidden, kernel),
                                          conv_gn(edge_hidden, edge_hidden, kernel))
            self.gate = nn.Linear(edge_hidden, 1)
            self.attn = nn.Linear(edge_hidden, 1)
        self.mp = nn.ModuleList([nn.Sequential(nn.Conv1d(hidden, hidden, 1), nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden))
                                 for _ in range(layers)])
        self.dim = hidden + (edge_hidden if use_edges else 0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.dim, n_out)

    def embed(self, batch):
        node, edge = batch["node"], batch["edge"]          # (B,n,5,T), (B,P,3,T)
        B, n, _, T = node.shape
        h = self.node_enc(node.reshape(B * n, 5, T)).reshape(B, n, -1, T)
        extras = {}
        if self.use_edges:
            P = edge.shape[1]
            e = edge[:, :, self.edge_feats]
            e = self.edge_enc(e.reshape(B * P, -1, T)).reshape(B, P, -1, T).mean(-1)   # (B,P,He)
            g = torch.sigmoid(self.gate(e)).squeeze(-1)                                 # (B,P)
            A = torch.zeros(B, n, n, device=node.device)
            A[:, self.pairs[:, 0], self.pairs[:, 1]] = g
            A[:, self.pairs[:, 1], self.pairs[:, 0]] = g
            A = A + torch.eye(n, device=node.device)
            A = A / A.sum(-1, keepdim=True)
            w = torch.softmax(self.attn(e).squeeze(-1), dim=1)                          # (B,P)
            e_read = (w.unsqueeze(-1) * e).sum(1)
            extras = {"edge_gate": g, "edge_attn": w}
        else:
            A = torch.eye(n, device=node.device).expand(B, n, n)
        for mp in self.mp:
            m = torch.einsum("bij,bjct->bict", A, h)
            m = mp(m.reshape(B * n, -1, T)).reshape(B, n, -1, T)
            h = F.relu(h + m)
        z = h.mean(dim=(1, 3))
        if self.use_edges:
            z = torch.cat([z, e_read], dim=1)
        return z, extras

    def forward(self, batch):
        z, extras = self.embed(batch)
        return self.head(self.drop(z)), extras


class Fusion(nn.Module):
    """Backbone (FCN on raw coordinates) + PCG module, concatenated embeddings."""

    def __init__(self, backbone: FCN, pcg: PCGNet, n_out: int, dropout: float = 0.2):
        super().__init__()
        self.backbone, self.pcg = backbone, pcg
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(backbone.dim + pcg.dim, n_out)

    def forward(self, batch):
        zb = self.backbone.embed(batch["raw"])
        zp, extras = self.pcg.embed(batch)
        return self.head(self.drop(torch.cat([zb, zp], 1))), extras


def build_model(name: str, n_out: int, raw_ch: int, n_nodes: int, pairs, mcfg: dict):
    pairs = torch.as_tensor(pairs)
    pc = dict(mcfg.get("pcg", {}))
    if name == "fcn":
        return FCN(raw_ch, n_out)
    if name == "pcg":
        return PCGNet(n_nodes, pairs, n_out, **pc)
    if name == "pcg_big":       # larger PCG (capacity check); sizes from cfg "pcg_big"
        return PCGNet(n_nodes, pairs, n_out, **{**pc, **mcfg.get("pcg_big", {})})
    if name == "pcg_reg":       # regularised PCG (diagnostic): dropout from cfg, weight decay in train.py
        return PCGNet(n_nodes, pairs, n_out, **{**pc, "dropout": mcfg.get("pcg_reg_dropout", 0.5)})
    if name == "pcg_noedge":
        return PCGNet(n_nodes, pairs, n_out, **{**pc, "use_edges": False})
    if name == "pcg_angle_only":
        return PCGNet(n_nodes, pairs, n_out, **{**pc, "edge_feats": (0, 1)})
    if name == "pcg_dist_only":
        return PCGNet(n_nodes, pairs, n_out, **{**pc, "edge_feats": (2,)})
    if name == "fcn_pcg":
        return Fusion(FCN(raw_ch, n_out), PCGNet(n_nodes, pairs, n_out, **pc), n_out)
    raise ValueError(f"unknown model {name}")
