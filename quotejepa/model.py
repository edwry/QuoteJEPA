"""Encoder and predictor: a 1D ViT over patched 1-second bars.

The layout follows I-JEPA / V-JEPA. The encoder embeds the visible tokens; a
narrower predictor transformer fills in embeddings at the hidden positions,
starting from learned mask tokens; the target is the same encoder applied to
the full window. As in LeJEPA there is no EMA teacher and no stop-gradient:
SIGReg (see ``sigreg.py``) is what prevents collapse.

A token is a 5-second patch of the 12 bar channels. Time enters twice: RoPE
encodes relative position inside the window, and a learned projection of
multi-scale sin / cos time-of-day features encodes absolute time since the
open (intraday seasonality: the open, lunch, the close).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bars import CHANNELS, SESSION_SECONDS


def rope_tables(head_dim: int, max_pos: int, base: float = 10000.0):
    """Rotary-embedding cos / sin tables, each ``(max_pos, head_dim // 2)``."""
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(max_pos).float(), inv)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin, pos):
    """Rotate queries / keys ``x`` (B, H, N, hd) by their token positions ``pos`` (N,)."""
    c = cos[pos][None, None]
    s = sin[pos][None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Block(nn.Module):
    """Pre-norm transformer block: bidirectional RoPE self-attention, then a GELU MLP."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cos, sin, pos):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.h, -1).transpose(1, 2)
                   for t in self.qkv(self.n1(x)).chunk(3, -1))
        o = F.scaled_dot_product_attention(apply_rope(q, cos, sin, pos),
                                           apply_rope(k, cos, sin, pos), v)
        x = x + self.proj(o.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.n2(x))


class QuoteJEPA(nn.Module):
    """JEPA over windows of ``span`` seconds; 16.2M parameters at the defaults.

    ``d, depth, heads`` size the encoder and ``pd, pdepth, pheads`` the predictor.
    """

    def __init__(self, in_ch=12, patch=5, span=2100, d=384, depth=8, heads=6,
                 pd=192, pdepth=4, pheads=4, tod_freqs=8):
        super().__init__()
        self.patch = patch
        self.span = span
        self.n_tokens = span // patch

        # Encoder. Time-of-day periods are log-spaced from 1 minute to 2 sessions.
        self.embed = nn.Conv1d(in_ch, d, patch, stride=patch)  # non-overlapping patches
        periods = torch.logspace(math.log10(60.0), math.log10(2.0 * SESSION_SECONDS), tod_freqs)
        self.register_buffer('periods', periods, persistent=False)
        self.tod = nn.Linear(2 * tod_freqs, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

        # Predictor: narrower (d -> pd -> d).
        self.pin = nn.Linear(d, pd)
        self.ptod = nn.Linear(2 * tod_freqs, pd, bias=False)
        self.mask_tok = nn.Parameter(torch.zeros(pd))
        self.pblocks = nn.ModuleList(Block(pd, pheads) for _ in range(pdepth))
        self.pnorm = nn.LayerNorm(pd)
        self.pout = nn.Linear(pd, d)

        cos, sin = rope_tables(d // heads, self.n_tokens)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        pcos, psin = rope_tables(pd // pheads, self.n_tokens)
        self.register_buffer('pcos', pcos, persistent=False)
        self.register_buffer('psin', psin, persistent=False)

        self.apply(self._init)
        nn.init.trunc_normal_(self.mask_tok, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear | nn.Conv1d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _tod(self, sec):
        """Seconds since the open (B, N) -> sin / cos time-of-day features (B, N, 2F)."""
        ang = 2.0 * math.pi * sec.unsqueeze(-1) / self.periods
        return torch.cat((ang.sin(), ang.cos()), dim=-1)

    def _centers(self, sec0, pos):
        """Window starts (B,) and token positions (N,) -> token-center times (B, N)."""
        return sec0.float()[:, None] + (pos.float()[None] + 0.5) * self.patch

    def tokens(self, x, sec0, pos=None):
        """Patchify bars (B, T, C) into tokens (B, T / patch, d) with time of day added.

        If ``x`` was permuted patch-wise (``masking.permute_patches``), ``pos``
        holds each patch's original position, so the time features stay correct.
        """
        z = self.embed(x.transpose(1, 2)).transpose(1, 2)
        if pos is None:
            pos = torch.arange(z.size(1), device=z.device)
        return z + self.tod(self._tod(self._centers(sec0, pos)))

    def encode(self, z, pos=None, taps=()):
        """Encode tokens (B, N, d) at positions ``pos`` (N,).

        Returns ``(out, mids)``: the final normalized embeddings and the raw
        outputs of the blocks whose indices are in ``taps``.
        """
        if pos is None:
            pos = torch.arange(z.size(1), device=z.device)
        mids = []
        for i, blk in enumerate(self.blocks):
            z = blk(z, self.cos, self.sin, pos)
            if i in taps:
                mids.append(z)
        return self.norm(z), mids

    def predict(self, ctx, visible, hidden, sec0):
        """Predict encoder embeddings (B, n_hid, d) at positions ``hidden``.

        ``ctx`` (B, n_vis, d) holds encoder outputs at positions ``visible``.
        Each hidden position starts as a learned mask token plus its time of day.
        """
        q = self.mask_tok + self.ptod(self._tod(self._centers(sec0, hidden)))
        p = torch.cat((self.pin(ctx), q), dim=1)
        pos = torch.cat((visible, hidden))
        for blk in self.pblocks:
            p = blk(p, self.pcos, self.psin, pos)
        return self.pout(self.pnorm(p[:, -hidden.numel():]))

    def forward(self, x, sec0, n_vis, n_hid, pos=None, taps=()):
        """One training pass over a (patch-wise permuted) window.

        Tokens ``[:n_vis]`` are visible and ``[n_vis:n_vis + n_hid]`` are hidden.
        Returns ``(pred, target, mids)``: predictions at the hidden tokens
        (B, n_hid, d), encoder embeddings of the full window (B, N, d), and the
        encoder's intermediate outputs at ``taps``.
        """
        z = self.tokens(x, sec0, pos)
        if pos is None:
            pos = torch.arange(z.size(1), device=z.device)
        target, mids = self.encode(z, pos, taps)
        ctx, _ = self.encode(z[:, :n_vis], pos[:n_vis])
        pred = self.predict(ctx, pos[:n_vis], pos[n_vis:n_vis + n_hid], sec0)
        return pred, target, mids

    def embed_context(self, x, sec0):
        """Encode an unmasked window of bars (B, T, C) -> (B, T / patch, d)."""
        return self.encode(self.tokens(x, sec0))[0]


def build_model(cfg: dict) -> QuoteJEPA:
    """Instantiate from a training config (``vars(args)``, as stored in checkpoints)."""
    return QuoteJEPA(in_ch=len(CHANNELS), patch=cfg['patch'], span=cfg['ctx'] + cfg['horizon'],
                     d=cfg['dim'], depth=cfg['depth'], heads=cfg['heads'],
                     pd=cfg['pdim'], pdepth=cfg['pdepth'])


def default_device() -> str:
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'
