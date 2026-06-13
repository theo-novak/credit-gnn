"""GraphSAGE and GAT for node-level credit-distress classification — PLAIN PyTorch.

Message passing is implemented directly via dense adjacency-matrix multiplies (no
torch-geometric, no scatter ops): the graphs here are small (hundreds of nodes), so a
dense (N, N) propagation is exact, fast and trivially differentiable. Both models emit a
single distress logit per node.

GraphSAGE (Hamilton, Ying & Leskovec 2017), mean aggregator:
    h_i^{l+1} = sigma( W_self h_i^l + W_nbr * mean_{j in N(i)} h_j^l )

GAT (Velickovic et al. 2018), single-head additive attention:
    e_ij = LeakyReLU( a_src . W h_i + a_dst . W h_j )      (over edges)
    alpha_ij = softmax_j(e_ij)                              (masked to neighbours)
    h_i^{l+1} = sigma( sum_j alpha_ij W h_j )
The attention weights ``alpha`` are learned, so the model can decide WHICH supply-chain /
creditor neighbours carry distress — the central claim over a fixed mean aggregator.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalise_adj(A: torch.Tensor, add_self_loops: bool = True) -> torch.Tensor:
    """Symmetric-normalised adjacency  D^{-1/2}(A + I)D^{-1/2}  (for SAGE propagation)."""
    n = A.shape[0]
    if add_self_loops:
        A = A + torch.eye(n, dtype=A.dtype, device=A.device)
    deg = A.sum(dim=1)
    dinv = torch.pow(torch.clamp(deg, min=1e-8), -0.5)
    return dinv.unsqueeze(1) * A * dinv.unsqueeze(0)


class SAGELayer(nn.Module):
    """One GraphSAGE mean-aggregator layer over a (row-normalised) adjacency."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_nbr = nn.Linear(in_dim, out_dim)

    def forward(self, h: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        nbr = A_norm @ h  # mean of neighbours (A_norm row-stochastic)
        return self.w_self(h) + self.w_nbr(nbr)


class GraphSAGE(nn.Module):
    """Two-layer GraphSAGE node classifier (single distress logit per node)."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        self.l1 = SAGELayer(in_dim, hidden)
        self.l2 = SAGELayer(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, X: torch.Tensor, A_rownorm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.l1(X, A_rownorm))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.l2(h, A_rownorm))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)


class GATLayer(nn.Module):
    """Single-head GAT layer with masked additive attention over a dense adjacency."""

    def __init__(self, in_dim: int, out_dim: int, leaky: float = 0.2) -> None:
        super().__init__()
        self.w = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(out_dim))
        self.a_dst = nn.Parameter(torch.empty(out_dim))
        self.leaky = leaky
        nn.init.xavier_uniform_(self.w.weight)
        nn.init.normal_(self.a_src, std=0.1)
        nn.init.normal_(self.a_dst, std=0.1)
        self._last_attn: torch.Tensor | None = None

    def forward(self, h: torch.Tensor, A_mask: torch.Tensor) -> torch.Tensor:
        wh = self.w(h)  # (N, out)
        src = wh @ self.a_src  # (N,)
        dst = wh @ self.a_dst  # (N,)
        # e_ij = LeakyReLU(src_i + dst_j); attention over j (neighbours of i).
        e = F.leaky_relu(src.unsqueeze(1) + dst.unsqueeze(0), self.leaky)
        # Mask to existing edges + self-loops; set non-edges to -inf before softmax.
        n = h.shape[0]
        adj = (A_mask > 0) | torch.eye(n, dtype=torch.bool, device=h.device)
        e = e.masked_fill(~adj, float("-inf"))
        alpha = F.softmax(e, dim=1)
        self._last_attn = alpha.detach()
        return alpha @ wh


class GAT(nn.Module):
    """Two-layer Graph Attention Network node classifier (single logit per node)."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.3) -> None:
        super().__init__()
        self.g1 = GATLayer(in_dim, hidden)
        self.g2 = GATLayer(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, X: torch.Tensor, A_mask: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.g1(X, A_mask))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.elu(self.g2(h, A_mask))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.head(h).squeeze(-1)

    @property
    def last_attention(self) -> torch.Tensor | None:
        return self.g1._last_attn


def build_gnn(kind: str, in_dim: int, hidden: int = 32, dropout: float = 0.3) -> nn.Module:
    """Factory: 'graphsage' or 'gat'."""
    kind = kind.lower()
    if kind in ("graphsage", "sage"):
        return GraphSAGE(in_dim, hidden, dropout)
    if kind == "gat":
        return GAT(in_dim, hidden, dropout)
    raise ValueError(f"unknown gnn kind: {kind!r}")
