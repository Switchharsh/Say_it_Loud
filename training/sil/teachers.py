"""Teacher models. Bandit v2 (Watcharasupat et al., CC BY-SA 4.0 weights), loaded without its training stack."""
import sys

import torch
import torch.nn.functional as F

from .paths import CKPT, THIRD_PARTY

STEMS = ["speech", "music", "sfx"]

BANDIT_KW = dict(
    in_channels=1, band_type="musical", n_bands=64, normalize_channel_independently=False,
    treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128, rnn_dim=256, bidirectional=True,
    rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh", hidden_activation_kwargs=None,
    complex_mask=True, use_freq_weights=True, n_fft=2048, win_length=2048, hop_length=512,
    window_fn="hann_window", wkwargs=None, power=None, center=True, normalized=True,
    pad_mode="reflect", onesided=True,
)


class BanditTeacher:
    sr = 48000

    def __init__(self, ckpt=CKPT / "checkpoint-multi.ckpt", device="cuda"):
        sys.path.insert(0, str(THIRD_PARTY / "bandit-v2"))
        from src.models.bandit.bandit import Bandit  # noqa: E402

        self.model = Bandit(stems=STEMS, fs=self.sr, **BANDIT_KW)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected[:5]
        self.missing = missing
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def separate(self, x, chunk_s=8.0, hop_s=4.0, batch=2):
        """x: mono float tensor at 48 kHz. Returns dict stem -> tensor, same length, overlap-added."""
        n = x.shape[-1]
        C, H = int(chunk_s * self.sr), int(hop_s * self.sr)
        pad = C - H
        xp = F.pad(x, (pad, pad + C))
        starts = list(range(0, xp.shape[-1] - C + 1, H))
        win = torch.hann_window(C, periodic=True, device=self.device)
        out = {s: torch.zeros(xp.shape[-1], device=self.device) for s in STEMS}
        norm = torch.zeros(xp.shape[-1], device=self.device)
        for b in range(0, len(starts), batch):
            st = starts[b:b + batch]
            chunk = torch.stack([xp[s:s + C] for s in st]).to(self.device)[:, None, :]
            res = self.model({"mixture": {"audio": chunk}})["estimates"]
            for i, s in enumerate(st):
                for stem in STEMS:
                    out[stem][s:s + C] += res[stem]["audio"][i, 0].float() * win
                norm[s:s + C] += win
        norm = norm.clamp_min(1e-3)
        return {s: (out[s] / norm)[pad:pad + n].cpu() for s in STEMS}
