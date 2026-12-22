"""Student models: small causal GTCRN-style separators at 24 kHz.

Design (following GTCRN, Rong et al., ICASSP 2024):
  STFT (32 ms window, 16 ms hop) -> features [log-magnitude-compressed real, imag, magnitude]
  -> band merging (linear below ~3 kHz, ERB-like bands above) -> subband feature unfolding
  -> conv encoder (frequency downsampling) -> causal grouped temporal convs (dilated)
  -> dual-path GRU (bidirectional across frequency inside a frame, unidirectional across time)
  -> conv decoder with skips -> band splitting -> complex ratio mask per stem.
Everything that looks across time is causal, so the model can run frame by frame.

Variants compared (all ~150K parameters in total):
  A: three specialists, one per stem (dialogue, music, effects) + mixture consistency
  B: two specialists (dialogue, music); effects = mix - dialogue - music
  C: one shared model with three outputs + mixture consistency
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
N_FFT = 768
HOP = 384
N_BINS = N_FFT // 2 + 1  # 385
N_LINEAR = 97  # bins kept as-is (0 .. ~3 kHz)
N_ERB = 64  # bands for the rest


def erb_matrices(n_bins=N_BINS, n_linear=N_LINEAR, n_erb=N_ERB, sr=SR):
    """Band merge (n_bins -> n_linear + n_erb) and split (inverse) matrices. Triangular ERB-spaced filters."""
    freqs = np.linspace(0, sr / 2, n_bins)
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    lo, hi = freqs[n_linear], freqs[-1]
    centers = inv(np.linspace(erb(lo), erb(hi), n_erb + 2))
    fb = np.zeros((n_erb, n_bins - n_linear))
    f = freqs[n_linear:]
    for i in range(n_erb):
        l, c, r = centers[i], centers[i + 1], centers[i + 2]
        fb[i] = np.clip(np.minimum((f - l) / (c - l + 1e-9), (r - f) / (r - c + 1e-9)), 0, None)
    fb[:, 0] = np.maximum(fb[:, 0], (np.arange(n_erb) == 0))
    fb[:, -1] = np.maximum(fb[:, -1], (np.arange(n_erb) == n_erb - 1))
    merge = fb / (fb.sum(1, keepdims=True) + 1e-9)  # average within band
    split = fb / (fb.sum(0, keepdims=True) + 1e-9)  # each bin = weighted mix of its bands
    return torch.tensor(merge, dtype=torch.float32), torch.tensor(split.T, dtype=torch.float32)


class BandMerge(nn.Module):
    def __init__(self):
        super().__init__()
        m, s = erb_matrices()
        self.register_buffer("m", m)
        self.register_buffer("s", s)

    def merge(self, x):  # (..., F=385) -> (..., 161)
        return torch.cat([x[..., :N_LINEAR], x[..., N_LINEAR:] @ self.m.T], -1)

    def split(self, x):  # (..., 161) -> (..., 385)
        return torch.cat([x[..., :N_LINEAR], x[..., N_LINEAR:] @ self.s.T], -1)


class CausalTimeConv(nn.Module):
    """Depthwise conv over time (left-padded, dilated) + pointwise, on (B, C, T, F)."""

    def __init__(self, ch, k=3, dil=1, groups=2):
        super().__init__()
        self.pad = (k - 1) * dil
        self.dw = nn.Conv2d(ch, ch, (k, 3), padding=(0, 1), dilation=(dil, 1), groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1, groups=groups)
        self.bn = nn.BatchNorm2d(ch)
        self.act = nn.PReLU(ch)

    def forward(self, x):
        y = F.pad(x, (0, 0, self.pad, 0))
        return x + self.act(self.bn(self.pw(self.dw(y))))


class DPGRU(nn.Module):
    """Dual-path GRU: bidirectional across frequency (within one frame), causal across time."""

    def __init__(self, ch, hidden):
        super().__init__()
        self.intra = nn.GRU(ch, hidden // 2, batch_first=True, bidirectional=True)
        self.intra_fc = nn.Linear(hidden, ch)
        self.intra_ln = nn.LayerNorm(ch)
        self.inter = nn.GRU(ch, hidden, batch_first=True)
        self.inter_fc = nn.Linear(hidden, ch)
        self.inter_ln = nn.LayerNorm(ch)

    def forward(self, x):  # (B, C, T, F)
        B, C, T, Fq = x.shape
        y = x.permute(0, 2, 3, 1).reshape(B * T, Fq, C)
        y = self.intra_ln(self.intra_fc(self.intra(y)[0])).reshape(B, T, Fq, C)
        x = x + y.permute(0, 3, 1, 2)
        y = x.permute(0, 3, 2, 1).reshape(B * Fq, T, C)
        y = self.inter_ln(self.inter_fc(self.inter(y)[0])).reshape(B, Fq, T, C)
        return x + y.permute(0, 3, 2, 1)


class TBlock(nn.Module):
    """Pre-LayerNorm transformer layer (multi-head self-attention + feed-forward), written with plain matmuls for ONNX."""

    def __init__(self, d, heads=4, ff=2):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))

    def split(self, x):  # (N, T, d) -> q, k, v each (N, h, T, dh)
        N, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(N, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        return q * self.dh ** -0.5, k, v

    def finish(self, x, a):  # a: (N, h, T, dh)
        N, h, T, dh = a.shape
        x = x + self.o(a.transpose(1, 2).reshape(N, T, h * dh))
        return x + self.ff(self.ln2(x))


class FreqAttn(TBlock):
    """Full self-attention across the frequency positions of one frame (learned position embedding)."""

    def __init__(self, d, heads, ff, n_freq):
        super().__init__(d, heads, ff)
        self.pos = nn.Parameter(torch.zeros(n_freq, d))

    def forward(self, x):  # (N, F, d)
        x = x + self.pos
        q, k, v = self.split(x)
        a = torch.softmax(q @ k.transpose(-1, -2), -1) @ v
        return self.finish(x, a)


class TimeAttn(TBlock):
    """Causal self-attention over the last `window` frames, with a learned bias per head and time offset.

    Offline it uses fused attention with a banded mask; streaming keeps the last window-1 keys/values as state.
    """

    def __init__(self, d, heads, ff, window):
        super().__init__(d, heads, ff)
        self.W = window
        # bias[h, j]: window slot j holds the frame (window-1-j) steps back; start with a mild recency preference
        self.bias = nn.Parameter(-0.05 * torch.arange(window - 1, -1, -1, dtype=torch.float32).repeat(heads, 1))

    def _band(self, qi, ki):
        """Additive mask (h, len(qi), len(ki)) for query times qi and key times ki."""
        W = self.W
        off = qi[:, None] - ki[None]  # query time - key time
        bias = self.bias[:, (W - 1 - off).clamp(0, W - 1)]  # slot W-1-off holds that offset
        return torch.where((off >= 0) & (off < W), bias, torch.tensor(float("-inf"), device=qi.device))

    def forward(self, x, chunk=256):  # (N, T, d)
        T, W = x.shape[1], self.W
        q, k, v = self.split(x)
        i = torch.arange(T, device=x.device)
        if T <= chunk:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=self._band(i, i)[None], scale=1.0)  # q pre-scaled
            return self.finish(x, a)
        # Long inputs (full-length evaluation): query blocks only see their own keys plus W-1 frames before,
        # so memory grows linearly in T. Same result as the single banded call.
        out = []
        for s in range(0, T, chunk):
            e, s0 = min(s + chunk, T), max(0, s - W + 1)
            m = self._band(i[s:e], i[s0:e])[None]
            out.append(F.scaled_dot_product_attention(q[:, :, s:e], k[:, :, s0:e], v[:, :, s0:e], attn_mask=m, scale=1.0))
        return self.finish(x, torch.cat(out, 2))

    def step(self, x, cache, valid):
        """x: (N, 1, d); cache: (N, 2, h, W-1, dh) past keys/values; valid: (1, W-1) 1 where a past frame exists."""
        q, k, v = self.split(x)
        K = torch.cat([cache[:, 0], k], 2)  # (N, h, W, dh)
        V = torch.cat([cache[:, 1], v], 2)
        vf = torch.cat([valid, torch.ones_like(valid[:, :1])], 1)  # (1, W)
        s = q @ K.transpose(-1, -2) + self.bias[None, :, None, :] + (1 - vf) * -1e9  # (N, h, 1, W)
        a = torch.softmax(s, -1) @ V
        return self.finish(x, a), torch.stack([K[:, :, 1:], V[:, :, 1:]], 1), vf[:, 1:]


class DPTransformer(nn.Module):
    """Dual-path transformer: attention across frequency within a frame, causal windowed attention across time."""

    def __init__(self, ch, heads=4, ff=2, window=32, n_freq=41):
        super().__init__()
        self.intra = FreqAttn(ch, heads, ff, n_freq)
        self.inter = TimeAttn(ch, heads, ff, window)

    def forward(self, x):  # (B, C, T, F)
        B, C, T, Fq = x.shape
        y = self.intra(x.permute(0, 2, 3, 1).reshape(B * T, Fq, C)).reshape(B, T, Fq, C)
        y = self.inter(y.permute(0, 2, 1, 3).reshape(B * Fq, T, C)).reshape(B, Fq, T, C)
        return y.permute(0, 3, 2, 1)


class GTCRNLike(nn.Module):
    """One small separator producing `n_out` complex masks."""

    def __init__(self, n_out=1, ch=16, hidden=32, n_dpgru=2, core="gru", window=32):
        super().__init__()
        self.n_out = n_out
        self.bands = BandMerge()
        self.sfe = 3  # subband feature extraction: each band sees its neighbours
        cin = 3 * self.sfe
        self.enc1 = nn.Sequential(nn.Conv2d(cin, ch, (1, 5), stride=(1, 2), padding=(0, 2)), nn.BatchNorm2d(ch), nn.PReLU(ch))
        self.enc2 = nn.Sequential(nn.Conv2d(ch, ch, (1, 5), stride=(1, 2), padding=(0, 2), groups=2), nn.BatchNorm2d(ch), nn.PReLU(ch))
        self.tconv = nn.Sequential(*[CausalTimeConv(ch, dil=d) for d in (1, 2, 5)])
        self.dp = nn.Sequential(*[DPGRU(ch, hidden) if core == "gru" else DPTransformer(ch, window=window) for _ in range(n_dpgru)])
        self.dtconv = nn.Sequential(*[CausalTimeConv(ch, dil=d) for d in (5, 2, 1)])
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(ch, ch, (1, 5), stride=(1, 2), padding=(0, 2), groups=2), nn.BatchNorm2d(ch), nn.PReLU(ch))
        self.dec1 = nn.ConvTranspose2d(ch, 2 * n_out, (1, 5), stride=(1, 2), padding=(0, 2))

    def masks(self, spec):
        """spec: complex (B, T, F). Returns complex masks (B, n_out, T, F)."""
        mag = spec.abs()
        comp = mag.clamp_min(1e-8) ** 0.3
        feat = torch.stack([spec.real / mag.clamp_min(1e-8) * comp, spec.imag / mag.clamp_min(1e-8) * comp, comp], 1)
        feat = self.bands.merge(feat)  # (B, 3, T, 161)
        u = F.pad(feat, (1, 1))
        feat = torch.cat([u[..., i:i + feat.shape[-1]] for i in range(self.sfe)], 1)
        e1 = self.enc1(feat)
        e2 = self.enc2(e1)
        h = self.dtconv(self.dp(self.tconv(e2)))
        d2 = self.dec2(h + e2)
        d2 = d2[..., : e1.shape[-1]] if d2.shape[-1] >= e1.shape[-1] else F.pad(d2, (0, e1.shape[-1] - d2.shape[-1]))
        d1 = self.dec1(d2 + e1)
        n = feat.shape[-1]
        d1 = d1[..., :n] if d1.shape[-1] >= n else F.pad(d1, (0, n - d1.shape[-1]))
        m = self.bands.split(d1)  # (B, 2*n_out, T, 385)
        m = m.view(m.shape[0], self.n_out, 2, m.shape[2], m.shape[3])
        mr, mi = m[:, :, 0], m[:, :, 1]
        # bounded complex mask (magnitude <= ~1.5 via tanh), as in common CRM practice
        mag_m = torch.sqrt(mr ** 2 + mi ** 2 + 1e-8)
        scale = 1.5 * torch.tanh(mag_m) / mag_m
        return torch.complex(mr * scale, mi * scale)


def stft(x):
    return torch.stft(x, N_FFT, HOP, N_FFT, torch.hann_window(N_FFT, device=x.device), center=True, return_complex=True).transpose(1, 2)


def istft(S, length):
    return torch.istft(S.transpose(1, 2), N_FFT, HOP, N_FFT, torch.hann_window(N_FFT, device=S.device), center=True, length=length)


STEMS = ["speech", "music", "sfx"]

# Widths chosen so the totals land near 150K parameters (printed by count_params).
VARIANTS = {
    "A": dict(models={"speech": 1, "music": 1, "sfx": 1}, ch=24, hidden=48, residual=None),
    "B": dict(models={"speech": 1, "music": 1}, ch=30, hidden=60, residual="sfx"),
    "C": dict(models={"all": 3}, ch=42, hidden=84, residual=None),
    # Size sweep of design A: compute grows ~with width squared, so x1.41 width ~ 2x compute, x2 width ~ 4x.
    "A2": dict(models={"speech": 1, "music": 1, "sfx": 1}, ch=34, hidden=68, residual=None),
    "A4": dict(models={"speech": 1, "music": 1, "sfx": 1}, ch=48, hidden=96, residual=None),
    # Transformer core (DPTransformer instead of DPGRU), three specialists like A; ch chosen to match A / A2 compute.
    "T": dict(models={"speech": 1, "music": 1, "sfx": 1}, ch=28, hidden=0, residual=None, core="attn"),
    "T2": dict(models={"speech": 1, "music": 1, "sfx": 1}, ch=44, hidden=0, residual=None, core="attn"),
}


class Separator(nn.Module):
    """Wraps one or more GTCRNLike nets into a three-stem separator for a given variant."""

    def __init__(self, variant):
        super().__init__()
        cfg = VARIANTS[variant]
        self.variant = variant
        self.residual = cfg["residual"]
        self.nets = nn.ModuleDict({k: GTCRNLike(n_out=n, ch=cfg["ch"], hidden=cfg["hidden"], core=cfg.get("core", "gru")) for k, n in cfg["models"].items()})

    def forward(self, x):
        """x: (B, N) mixture at 24 kHz. Returns (B, 3, N) stems in STEMS order."""
        S = stft(x)
        est = {}
        for k, net in self.nets.items():
            m = net.masks(S)
            names = STEMS if k == "all" else [k]
            for i, name in enumerate(names):
                est[name] = istft(S * m[:, i], x.shape[-1])
        if self.residual:
            est[self.residual] = x - sum(est.values())
            out = torch.stack([est[s] for s in STEMS], 1)
        else:
            out = torch.stack([est[s] for s in STEMS], 1)
            out = out + (x[:, None] - out.sum(1, keepdim=True)) / 3  # mixture consistency
        return out


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    for v in VARIANTS:
        sep = Separator(v)
        parts = {k: count_params(n) for k, n in sep.nets.items()}
        print(v, count_params(sep), parts)
        y = sep(torch.randn(2, SR * 2))
        print("  out", tuple(y.shape))
