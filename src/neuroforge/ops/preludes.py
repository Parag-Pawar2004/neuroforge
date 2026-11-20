"""Source text of the custom ``nn.Module`` blocks used by advanced ops.

Each entry is the *single source of truth* for a block: the in-app module is created by executing this
exact text, the generated ``model.py`` embeds the same text, and the browser engine reads it from
``site/data.json``. So the in-app model, the generated code and the in-browser code cannot drift apart.
"""

from __future__ import annotations

import torch
from torch import nn

PRELUDES: dict[str, str] = {
    "SelfAttention": '''
class SelfAttention(nn.Module):
    """Multi-head self-attention over a [B, T, D] sequence."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x, x, x, need_weights=False)[0]
''',
    "TransformerBlock": '''
class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block (attention + MLP, both residual) over [B, T, D]."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))
''',
    "PositionalEncoding": '''
class PositionalEncoding(nn.Module):
    """Adds fixed sinusoidal position information to a [B, T, D] sequence."""

    def __init__(self, length: int, dim: int) -> None:
        super().__init__()
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        step = torch.arange(0, dim, 2, dtype=torch.float32)
        freq = torch.exp(step * (-torch.log(torch.tensor(10000.0)) / dim))
        pe = torch.zeros(length, dim)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)[:, : dim // 2]
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe
''',
    "Recurrent": '''
class Recurrent(nn.Module):
    """LSTM or GRU over a [B, T, D] sequence; returns every step or only the last one."""

    def __init__(self, kind: str, dim: int, hidden: int, return_sequences: bool) -> None:
        super().__init__()
        self.rnn = (nn.LSTM if kind == "LSTM" else nn.GRU)(dim, hidden, batch_first=True)
        self.return_sequences = return_sequences

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rnn(x)[0]
        return out if self.return_sequences else out[:, -1]
''',
    "FourierFeatures": '''
class FourierFeatures(nn.Module):
    """Random Fourier features [sin(2 pi x B), cos(2 pi x B)]: help networks fit high frequencies."""

    def __init__(self, dim: int, features: int, scale: float) -> None:
        super().__init__()
        self.register_buffer("proj", torch.randn(dim, features) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = 2 * torch.pi * x @ self.proj
        return torch.cat([torch.sin(z), torch.cos(z)], dim=-1)
''',
    "Sine": '''
class Sine(nn.Module):
    """sin(w0 * x): the SIREN activation for smooth signals and physics-informed networks."""

    def __init__(self, w0: float) -> None:
        super().__init__()
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * x)
''',
    "ODEBlock": '''
class ODEBlock(nn.Module):
    """Neural ODE layer: integrates dh/dt = f(h) from t=0 to t=1 with a fixed-step solver."""

    def __init__(self, dim: int, hidden: int, steps: int, method: str) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, dim))
        self.steps = steps
        self.method = method

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        dt = 1.0 / self.steps
        for _ in range(self.steps):
            if self.method == "euler":
                h = h + dt * self.f(h)
            else:
                k1 = self.f(h)
                k2 = self.f(h + 0.5 * dt * k1)
                k3 = self.f(h + 0.5 * dt * k2)
                k4 = self.f(h + dt * k3)
                h = h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return h
''',
    "GCNConv": '''
class GCNConv(nn.Module):
    """Graph convolution (Kipf & Welling): x [B, N, F], adjacency [B, N, N] -> [B, N, out]."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, out, bias=False)
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a = adj.clamp(min=0) + torch.eye(adj.shape[-1], dtype=adj.dtype, device=adj.device)
        d = a.sum(-1).rsqrt()
        a = d.unsqueeze(-1) * a * d.unsqueeze(-2)
        return a @ self.lin(x) + self.bias
''',
    "SAGEConv": '''
class SAGEConv(nn.Module):
    """GraphSAGE (mean aggregator): combines each node with the mean of its neighbours."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(dim, out)
        self.lin_neigh = nn.Linear(dim, out, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a = adj.clamp(min=0)
        mean = (a @ x) / a.sum(-1, keepdim=True).clamp(min=1)
        return self.lin_self(x) + self.lin_neigh(mean)
''',
    "GINConv": '''
class GINConv(nn.Module):
    """Graph Isomorphism Network layer: MLP((1 + eps) * x + sum of neighbours)."""

    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, out), nn.ReLU(), nn.Linear(out, out))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return self.mlp((1 + self.eps) * x + adj.clamp(min=0) @ x)
''',
    "GATConv": '''
class GATConv(nn.Module):
    """Graph attention (Velickovic et al.): every node attends over its neighbours, per head."""

    def __init__(self, dim: int, out: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.lin = nn.Linear(dim, out, bias=False)
        self.att_src = nn.Parameter(torch.randn(heads, out // heads) * 0.1)
        self.att_dst = nn.Parameter(torch.randn(heads, out // heads) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        n = x.shape[1]
        h = self.lin(x).reshape(x.shape[0], n, self.heads, -1)
        src = (h * self.att_src).sum(-1)
        dst = (h * self.att_dst).sum(-1)
        e = nn.functional.leaky_relu(dst.unsqueeze(2) + src.unsqueeze(1), 0.2)
        eye = torch.eye(n, dtype=adj.dtype, device=adj.device)
        mask = (adj.clamp(min=0) + eye) > 0
        e = e.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(e, dim=2)
        out = torch.einsum("bijh,bjhc->bihc", alpha, h)
        return out.reshape(x.shape[0], n, -1) + self.bias
''',
}

_CLASSES: dict[str, type[nn.Module]] = {}


def load_class(name: str) -> type[nn.Module]:
    """Execute the prelude text for ``name`` and return the class (cached)."""
    if name not in _CLASSES:
        ns: dict[str, object] = {"torch": torch, "nn": nn}
        exec(compile(PRELUDES[name], f"<neuroforge prelude {name}>", "exec"), ns)  # noqa: S102
        _CLASSES[name] = ns[name]  # type: ignore[assignment]
    return _CLASSES[name]


def build(name: str, *args: object) -> nn.Module:
    return load_class(name)(*args)
