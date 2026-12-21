"""Train one student variant (A, B or C) on precomputed DnR arrays (see sil.prep).

Each training example is a continuous 4 s segment at 24 kHz:
  * with probability 1 - p_remix: the original DnR mixture; the loss combines ground truth and teacher targets,
      L = alpha * L(est, gt) + (1 - alpha) * L(est, teacher)
  * with probability p_remix: a new mixture built from stems of three different clips with random gains;
      only ground truth exists for it, so L = L(est, gt).
Per-stem loss = thresholded negative SNR (stable for near-silent stems) + multi-resolution STFT magnitude loss.
All variants get the same data, steps, batch size and optimiser, so results are comparable.

Usage: python -m sil.train --variant A --steps 30000 --name A
"""
import argparse
import json
import math
import queue
import random
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import si_sdr
from .paths import DATA, RUNS
from .student import SR, STEMS, VARIANTS, Separator, count_params

PREP = DATA / "prep"


class Clips:
    """Memory-mapped int16 arrays (6, N): rows 0-2 ground truth, 3-5 teacher."""

    def __init__(self, split, list_file=None):
        self.split = split
        self.fixed = list_file is not None
        self.paths = [DATA / l.strip() for l in open(list_file) if l.strip()] if self.fixed else self._list()
        self.arrs = [np.load(p, mmap_mode="r") for p in self.paths]

    def _list(self):
        return sorted(p for p in PREP.glob(f"*/{self.split}/*.npy") if not p.name.endswith(".tmp.npy"))

    def refresh(self):
        if self.fixed:
            return 0
        have = set(self.paths)
        new = [p for p in self._list() if p not in have]
        for p in new:
            self.paths.append(p)
            self.arrs.append(np.load(p, mmap_mode="r"))
        return len(new)

    def seg(self, i, n, rows):
        a = self.arrs[i]
        st = random.randint(0, max(0, a.shape[1] - n))
        x = np.asarray(a[rows, st:st + n], dtype=np.float32) / 32767
        if x.shape[1] < n:
            x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
        return x


def make_batch(clips, bs, n, p_remix):
    gts, tchs, has_t = [], [], []
    for _ in range(bs):
        if random.random() < p_remix:
            idx = random.sample(range(len(clips.arrs)), 3) if len(clips.arrs) >= 3 else [random.randrange(len(clips.arrs)) for _ in range(3)]
            g = np.stack([clips.seg(idx[k], n, [k])[0] for k in range(3)])
            g *= 10 ** (np.random.uniform(-6, 6, (3, 1)) / 20)
            gts.append(g)
            tchs.append(g)
            has_t.append(0.0)
        else:
            x = clips.seg(random.randrange(len(clips.arrs)), n, list(range(6)))
            gts.append(x[:3])
            tchs.append(x[3:])
            has_t.append(1.0)
    g = torch.from_numpy(np.stack(gts))
    t = torch.from_numpy(np.stack(tchs))
    # random overall level so the model is robust to quiet and loud sites
    gain = 10 ** (torch.empty(bs, 1, 1).uniform_(-12, 6) / 20)
    return g * gain, t * gain, torch.tensor(has_t)


def snr_loss(est, ref, mix, tau=1e-3):
    """Negative SNR with a soft threshold relative to the mixture (Wisdom et al., 2020). est/ref: (B,S,N)."""
    err = ((est - ref) ** 2).sum(-1)
    sig = (ref ** 2).sum(-1)
    floor = tau * (mix ** 2).sum(-1, keepdim=True)
    return 10 * torch.log10(err + floor + 1e-8) - 10 * torch.log10(sig + floor + 1e-8)


def mrstft_loss(est, ref):
    """Mean L1 on compressed magnitudes over three resolutions. est/ref: (B,S,N) -> (B,S)."""
    B, S, N = est.shape
    e, r = est.reshape(B * S, N), ref.reshape(B * S, N)
    tot = 0
    for nfft in (256, 512, 1024):
        w = torch.hann_window(nfft, device=est.device)
        E = torch.stft(e, nfft, nfft // 4, nfft, w, return_complex=True).abs().clamp_min(1e-7) ** 0.3
        R = torch.stft(r, nfft, nfft // 4, nfft, w, return_complex=True).abs().clamp_min(1e-7) ** 0.3
        tot = tot + (E - R).abs().mean((-1, -2))
    return (tot / 3).view(B, S)


def loss_fn(est, ref, mix):
    return snr_loss(est, ref, mix) + 10 * mrstft_loss(est, ref)


def validate(model, clips, device, seg_s=10):
    """Mean SI-SDR per stem on validation clips (non-overlapping 10 s segments, silent refs skipped)."""
    model.eval()
    n = seg_s * SR
    scores = {s: [] for s in STEMS}
    with torch.no_grad():
        for a in clips.arrs:
            gt = np.asarray(a[:3], dtype=np.float32) / 32767
            L = gt.shape[1] // n * n
            segs = torch.from_numpy(gt[:, :L]).view(3, -1, n).transpose(0, 1)  # (K,3,n)
            est = model(segs.sum(1).to(device)).cpu().numpy()
            for k in range(segs.shape[0]):
                for i, s in enumerate(STEMS):
                    r = segs[k, i].numpy().astype(np.float64)
                    if 20 * np.log10(np.sqrt((r ** 2).mean()) + 1e-12) < -50:
                        continue
                    scores[s].append(si_sdr(est[k, i].astype(np.float64), r))
    model.train()
    out = {s: float(np.mean(v)) if v else float("nan") for s, v in scores.items()}
    out["mean"] = float(np.mean([out[s] for s in STEMS]))
    return out


def load_student(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = Separator(ck["variant"]).to(device)
    m.load_state_dict(ck["model"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--name", default=None)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seg", type=float, default=4.0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of ground truth vs teacher on original mixes")
    ap.add_argument("--p_remix", type=float, default=0.5)
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_list", default=None, help="file with clip paths relative to DATA (fixed set, no refresh)")
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast for the network (losses stay fp32)")
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"
    out = RUNS / (a.name or a.variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    log = open(out / "log.jsonl", "a")

    train, val = Clips("train", a.train_list), Clips("val")
    print(f"train clips {len(train.arrs)}  val clips {len(val.arrs)}", flush=True)
    model = Separator(a.variant).to(dev)
    print(f"variant {a.variant}: {count_params(model)} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    n = int(a.seg * SR)
    best, t0, run_loss = -1e9, time.time(), []
    batches = queue.Queue(maxsize=8)

    def producer(seed):
        random.seed(seed)
        np.random.seed(seed)
        while True:
            batches.put(make_batch(train, a.bs, n, a.p_remix))

    for w in range(3):
        threading.Thread(target=producer, args=(a.seed * 100 + w,), daemon=True).start()
    for step in range(1, a.steps + 1):
        if step % 2000 == 0:
            k = train.refresh()
            if k:
                print(f"added {k} new training clips -> {len(train.arrs)}", flush=True)
        g, t, has_t = batches.get()
        g, t, has_t = g.to(dev), t.to(dev), has_t.to(dev)
        mix = g.sum(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(a.amp)):
            est = model(mix)
        est = est.float()
        lg = loss_fn(est, g, mix).mean(1)
        lt = loss_fn(est, t, mix).mean(1)
        w = a.alpha * has_t + (1 - has_t)
        loss = (w * lg + (1 - w) * lt).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        run_loss.append(loss.item())
        if step % 100 == 0:
            print(f"step {step} loss {np.mean(run_loss):.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            run_loss = []
        if step % a.val_every == 0 or step == a.steps:
            v = validate(model, val, dev)
            rec = {"step": step, "time_s": round(time.time() - t0), **{k: round(x, 3) for k, x in v.items()}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("VAL", rec, flush=True)
            ck = {"variant": a.variant, "model": model.state_dict(), "step": step, "val": v}
            torch.save(ck, out / "last.pt")
            if v["mean"] > best:
                best = v["mean"]
                torch.save(ck, out / "best.pt")
    print("done best", best, flush=True)


if __name__ == "__main__":
    main()
