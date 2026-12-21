"""Frame-by-frame (streaming) version of a trained Separator, for export to the browser.

One call = one hop (384 samples = 16 ms at 24 kHz) of new input -> one hop of output per stem.
The STFT, mask, inverse STFT and overlap-add all happen inside the step, so the browser only moves audio.
The STFT uses a DFT matrix (n_fft = 768 is not a power of two), which ONNX runs as two small matmuls.
State carried between calls:
  * the previous input hop (the analysis window spans two hops),
  * the overlap-add tail of the previous frame (one per stem),
  * per network: the history of every causal time convolution and the hidden state of every time GRU.
Output is the offline result delayed by one hop: algorithmic latency = 32 ms (one window).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .student import HOP, N_BINS, N_FFT, STEMS, CausalTimeConv, DPGRU, DPTransformer, GTCRNLike, Separator


def _window():
    return torch.hann_window(N_FFT, periodic=True)


class DFT(nn.Module):
    def __init__(self):
        super().__init__()
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_BINS, dtype=torch.float64)
        ang = 2 * math.pi * n[:, None] * k[None] / N_FFT
        w = _window().double()
        self.register_buffer("fr", (w[:, None] * torch.cos(ang)).float())  # (768, 385)
        self.register_buffer("fi", (-w[:, None] * torch.sin(ang)).float())
        # inverse real DFT with synthesis window; bins 1..383 count twice (Hermitian symmetry)
        c = torch.full((N_BINS,), 2.0, dtype=torch.float64)
        c[0] = c[-1] = 1.0
        ir = (c[:, None] * torch.cos(ang.T)) / N_FFT * w[None]
        ii = (-c[:, None] * torch.sin(ang.T)) / N_FFT * w[None]
        self.register_buffer("ir", ir.float())  # (385, 768)
        self.register_buffer("ii", ii.float())
        wsq = w ** 2
        self.register_buffer("norm", (1.0 / (wsq[:HOP] + wsq[HOP:])).float())  # overlap-add normaliser (384,)


def _net_state_shapes(net: GTCRNLike, B):
    """Shapes of the streaming state of one GTCRNLike network."""
    ch = net.enc1[0].out_channels
    f2 = 41  # 161 bands -> 81 -> 41 after two stride-2 convs
    shapes = []
    for tc in list(net.tconv) + list(net.dtconv):
        shapes.append((B, ch, tc.pad, f2))
    for dp in net.dp:
        shapes += _core_state_shapes(dp, B, f2)
    return shapes


def _core_state_shapes(dp, B, f2):
    if isinstance(dp, DPGRU):
        return [(1, B * f2, dp.inter.hidden_size)]  # time-GRU hidden state
    t = dp.inter  # DPTransformer: past keys/values of the time attention + which slots hold real frames
    return [(B * f2, 2, t.h, t.W - 1, t.dh), (1, t.W - 1)]


def _dpt_step(dp: DPTransformer, x, cache, valid):
    B, C, T, Fq = x.shape  # T == 1
    y = dp.intra(x.permute(0, 2, 3, 1).reshape(B, Fq, C))
    y, cache, valid = dp.inter.step(y.reshape(B * Fq, 1, C), cache, valid)
    return y.reshape(B, Fq, 1, C).permute(0, 3, 2, 1), cache, valid


def _tconv_step(tc: CausalTimeConv, x, hist):
    """x: (B, C, 1, F); hist: (B, C, pad, F) -> y, new hist."""
    buf = torch.cat([hist, x], 2)
    y = x + tc.act(tc.bn(tc.pw(tc.dw(buf))))
    return y, buf[:, :, 1:]


def _dpgru_step(dp: DPGRU, x, h):
    B, C, T, Fq = x.shape  # T == 1
    y = x.permute(0, 2, 3, 1).reshape(B * T, Fq, C)
    y = dp.intra_ln(dp.intra_fc(dp.intra(y)[0])).reshape(B, T, Fq, C)
    x = x + y.permute(0, 3, 1, 2)
    y = x.permute(0, 3, 2, 1).reshape(B * Fq, T, C)
    o, h = dp.inter(y, h)
    y = dp.inter_ln(dp.inter_fc(o)).reshape(B, Fq, T, C)
    return x + y.permute(0, 3, 2, 1), h


def _net_step(net: GTCRNLike, re, im, states):
    """re, im: (B, 1, 385) one frame. Returns mask re/im (B, n_out, 1, 385) and new states."""
    mag = torch.sqrt(re ** 2 + im ** 2)
    comp = mag.clamp_min(1e-8) ** 0.3
    inv = comp / mag.clamp_min(1e-8)
    feat = torch.stack([re * inv, im * inv, comp], 1)  # (B, 3, 1, 385)
    feat = net.bands.merge(feat)
    u = F.pad(feat, (1, 1))
    feat = torch.cat([u[..., i:i + feat.shape[-1]] for i in range(net.sfe)], 1)
    e1 = net.enc1(feat)
    e2 = net.enc2(e1)
    new, k = [], 0
    h = e2
    for tc in net.tconv:
        h, s = _tconv_step(tc, h, states[k]); new.append(s); k += 1
    n_tc2 = len(net.dtconv)
    core_states = list(states[len(net.tconv) + n_tc2:])
    new_gru, j = [], 0
    for dp in net.dp:
        if isinstance(dp, DPGRU):
            h, g = _dpgru_step(dp, h, core_states[j]); new_gru.append(g); j += 1
        else:
            h, c, v = _dpt_step(dp, h, core_states[j], core_states[j + 1]); new_gru += [c, v]; j += 2
    for tc in net.dtconv:
        h, s = _tconv_step(tc, h, states[k]); new.append(s); k += 1
    new += new_gru
    d2 = net.dec2(h + e2)
    d2 = d2[..., : e1.shape[-1]] if d2.shape[-1] >= e1.shape[-1] else F.pad(d2, (0, e1.shape[-1] - d2.shape[-1]))
    d1 = net.dec1(d2 + e1)
    n = feat.shape[-1]
    d1 = d1[..., :n] if d1.shape[-1] >= n else F.pad(d1, (0, n - d1.shape[-1]))
    m = net.bands.split(d1)
    m = m.view(m.shape[0], net.n_out, 2, m.shape[2], m.shape[3])
    mr, mi = m[:, :, 0], m[:, :, 1]
    mag_m = torch.sqrt(mr ** 2 + mi ** 2 + 1e-8)
    scale = 1.5 * torch.tanh(mag_m) / mag_m
    return mr * scale, mi * scale, new


class StreamingSeparator(nn.Module):
    def __init__(self, sep: Separator):
        super().__init__()
        self.sep = sep.eval()
        self.dft = DFT()
        self.names = list(sep.nets.keys())

    def state_shapes(self, B=1):
        shapes = [(B, HOP), (B, 3, HOP)]  # previous input hop, overlap-add tail
        for k in self.names:
            shapes += _net_state_shapes(self.sep.nets[k], B)
        return shapes

    def init_state(self, B=1):
        return [torch.zeros(s) for s in self.state_shapes(B)]

    def forward(self, x, *state):
        """x: (B, 384) new samples. Returns (y (B, 3, 384), *new_state)."""
        prev, tail = state[0], state[1]
        frame = torch.cat([prev, x], -1)  # (B, 768)
        re = (frame @ self.dft.fr)[:, None]  # (B, 1, 385)
        im = (frame @ self.dft.fi)[:, None]
        est, new_states, k = {}, [], 2
        for name in self.names:
            net = self.sep.nets[name]
            n_st = len(_net_state_shapes(net, 1))
            mr, mi, ns = _net_step(net, re, im, list(state[k:k + n_st]))
            k += n_st
            new_states += ns
            yr = re[:, None] * mr - im[:, None] * mi  # (B, n_out, 1, 385)
            yi = re[:, None] * mi + im[:, None] * mr
            fr = (yr @ self.dft.ir + yi @ self.dft.ii)[:, :, 0]  # (B, n_out, 768)
            for i, s in enumerate(STEMS if name == "all" else [name]):
                est[s] = fr[:, i]
        if self.sep.residual:
            frames = torch.stack([est[s] if s in est else torch.zeros_like(frame) for s in STEMS], 1)
        else:
            frames = torch.stack([est[s] for s in STEMS], 1)  # (B, 3, 768)
        out = (tail + frames[..., :HOP]) * self.dft.norm
        new_tail = frames[..., HOP:]
        # mixture consistency / residual on the finished samples (prev hop of the input)
        if self.sep.residual:
            r = STEMS.index(self.sep.residual)
            others = out.sum(1) - out[:, r]
            out = torch.cat([out[:, :r], (prev - others)[:, None], out[:, r + 1:]], 1)
        else:
            out = out + (prev[:, None] - out.sum(1, keepdim=True)) / 3
        return (out, x, new_tail, *new_states)


def check(variant="C", seconds=3.0):
    """Compare streaming output with the offline model (random weights, eval mode)."""
    from .student import SR

    torch.manual_seed(0)
    sep = Separator(variant).eval()
    st = StreamingSeparator(sep)
    x = torch.randn(1, int(SR * seconds)) * 0.1
    n = x.shape[-1] // HOP * HOP
    x = x[:, :n]
    x[:, : 4 * HOP] = 0  # start from silence so the offline reflect padding matches the zero initial state
    with torch.no_grad():
        off = sep(x)
        s = st.init_state()
        outs = []
        for i in range(0, n, HOP):
            o, *s = st(x[:, i:i + HOP], *s)
            outs.append(o)
    on = torch.cat(outs, -1)[..., HOP:]  # one hop of delay
    ref = off[..., : on.shape[-1]]
    err = (on[..., :-HOP] - ref[..., :-HOP]).abs().max().item()
    print(f"{variant}: max abs diff {err:.2e} (signal max {ref.abs().max().item():.2e})")
    return err


if __name__ == "__main__":
    import sys

    for v in sys.argv[1:] or ["A", "B", "C", "T"]:
        check(v)
