"""Evaluation on CineAudioDB (real films) and DnR v3 validation clips.

CineAudioDB gives, per film, the dialogue/music/sfx stems and the real production mix. The production mix is not
the plain sum of the stems (ducking, mastering), so we score two inputs:
  linear     = dialogue + music + sfx       (what a separator is trained for)
  production = the mix that was actually released (what users hear), time-aligned to the stems by cross-correlation, and
               each 10 s segment re-aligned within ±60 ms before scoring (the offset drifts within some films)
References are always the stems. Everything is scored mono at 24 kHz with median SI-SDR / SDR over 10 s segments
(silent reference segments skipped). "mixture" rows are the score of doing nothing (estimate = input mix).

Usage:
  python -m sil.evaluate teacher          # Bandit v2 on CineAudioDB + DnR val
  python -m sil.evaluate student RUN_DIR  # a trained student checkpoint (RUN_DIR/best.pt)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

from .audio import load_mono
from .metrics import segment_scores
from .paths import DATA
from .student import SR, STEMS

CINE = DATA / "cineaudiodb"
CINE_STEMS = {"speech": "dialogue", "music": "music", "sfx": "sfx"}
RESULTS = Path(__file__).resolve().parents[1] / "results"


def cine_films():
    for d in sorted(CINE.glob("film_*")):
        if all((d / f"{f}.flac").is_file() for f in CINE_STEMS.values()):
            yield d


def align(x, ref, sr, max_ms=200, seconds=120):
    """Shift x so it lines up with ref (cross-correlation on the first `seconds`, lag up to max_ms)."""
    from scipy.signal import fftconvolve

    n = min(len(ref), len(x), int(seconds * sr))
    a, b = ref[:n].numpy(), x[:n].numpy()
    c = fftconvolve(b, a[::-1], mode="full")
    m = int(max_ms * sr / 1000)
    mid = n - 1
    lag = int(np.argmax(np.abs(c[mid - m: mid + m + 1]))) - m
    if lag > 0:  # x is late
        x = torch.cat([x[lag:], torch.zeros(lag)])
    elif lag < 0:
        x = torch.cat([torch.zeros(-lag), x[:lag]])
    return x, lag


def load_cine(d, sr):
    refs = [load_mono(d / f"{CINE_STEMS[s]}.flac", sr) for s in STEMS]
    n = min(len(r) for r in refs)
    prod = None
    if (d / "production_mix.flac").is_file():  # films 07/08 are linear only
        prod = load_mono(d / "production_mix.flac", sr)
        n = min(n, len(prod))
    refs = torch.stack([r[:n] for r in refs])
    mixes = {"linear": refs.sum(0)}
    if prod is not None:  # the released mix can be offset from the stems (film_06: 23.75 ms late)
        mixes["production"], _ = align(prod[:n], mixes["linear"], sr)
    return refs, mixes


def score(est24, refs24, max_lag_ms=0.0):
    """est24, refs24: (3, N) tensors at 24 kHz -> {stem: {si_sdr, sdr, n}}."""
    out = {}
    for i, s in enumerate(STEMS):
        si, sd, k = segment_scores(est24[i].numpy().astype(np.float64), refs24[i].numpy().astype(np.float64), SR,
                                   max_lag_ms=max_lag_ms)
        out[s] = {"si_sdr": round(si, 2), "sdr": round(sd, 2), "n": k}
    # speech intelligibility of the dialogue estimate (ESTOI, 0..1), on the whole signal
    from pystoi import stoi

    r, e = refs24[0].numpy().astype(np.float64), est24[0].numpy().astype(np.float64)
    out["speech"]["estoi"] = round(float(stoi(r, e, SR, extended=True)), 3) if np.abs(r).max() > 0 else float("nan")
    return out


def dnr_val_clips():
    for p in sorted((DATA / "prep").glob("*/val/*.npy")):
        yield p.parts[-3], p.stem, p


def load_prep(p):
    a = torch.from_numpy(np.load(p).astype(np.float32) / 32767)
    return a[:3], a[3:]


def run(sep24=None, sep48=None, name="model", with_mixture=False):
    """sep24: fn(mix24 (N,)) -> (3, N) at 24 kHz.  sep48: fn(mix48) -> (3, N48) at 48 kHz (teacher)."""
    res = {"cineaudiodb": {}, "dnr_val": {}}
    for d in cine_films():
        if sep48 is not None:
            refs48, mixes48 = load_cine(d, 48000)
            refs = AF.resample(refs48, 48000, SR)
        else:
            refs, mixes48 = load_cine(d, SR)
        for kind, mix in mixes48.items():
            with torch.no_grad():
                est = AF.resample(sep48(mix), 48000, SR) if sep48 is not None else sep24(mix)
            n = min(est.shape[-1], refs.shape[-1])
            lag = 60.0 if kind == "production" else 0.0  # released mixes drift against the stems by up to ~50 ms
            r = {name: score(est[:, :n], refs[:, :n], lag)}
            if with_mixture:
                m = mix if sep48 is None else AF.resample(mix, 48000, SR)
                r["mixture"] = score(m[None, :n].expand(3, -1), refs[:, :n], lag)
            res["cineaudiodb"].setdefault(d.name, {})[kind] = r
            print(d.name, kind, json.dumps(r), flush=True)
    for lang, cid, p in dnr_val_clips():
        gt, teach = load_prep(p)
        mix = gt.sum(0)
        if sep48 is not None:  # teacher outputs were precomputed in prep
            est = teach
        else:
            with torch.no_grad():
                est = sep24(mix)
        r = {name: score(est, gt)}
        if with_mixture:
            r["mixture"] = score(mix[None].expand(3, -1), gt)
        res["dnr_val"].setdefault(lang, {})[cid] = r
    res["summary"] = summarize(res, name, with_mixture)
    print(json.dumps(res["summary"], indent=1))
    return res


def _mean(vals):
    vals = [v for v in vals if v == v]
    return round(float(np.mean(vals)), 2) if vals else float("nan")


def summarize(res, name, with_mixture):
    who = [name] + (["mixture"] if with_mixture else [])
    out = {}
    for w in who:
        for kind in ("linear", "production"):
            films = [f[kind][w] for f in res["cineaudiodb"].values() if kind in f]
            out[f"{w}/cine_{kind}"] = {s: _mean([f[s]["si_sdr"] for f in films]) for s in STEMS}
            out[f"{w}/cine_{kind}"]["estoi"] = _mean([f["speech"].get("estoi", float("nan")) for f in films])
        for lang, clips in res["dnr_val"].items():
            out[f"{w}/dnr_{lang}"] = {s: _mean([c[w][s]["si_sdr"] for c in clips.values()]) for s in STEMS}
            out[f"{w}/dnr_{lang}"]["estoi"] = _mean([c[w]["speech"].get("estoi", float("nan")) for c in clips.values()])
    return out


def main():
    RESULTS.mkdir(exist_ok=True)
    if sys.argv[1] == "teacher":
        from .teachers import BanditTeacher

        t = BanditTeacher()
        def sep48(mix):
            est = t.separate(mix)
            return torch.stack([est[s] for s in STEMS])[:, : mix.shape[-1]]

        res = run(sep48=sep48, name="bandit_v2", with_mixture=True)
        (RESULTS / "teacher_bandit_v2.json").write_text(json.dumps(res, indent=1))
    elif sys.argv[1] == "student":
        from .train import load_student

        run_dir = Path(sys.argv[2])
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = load_student(run_dir / "best.pt", dev).eval()

        def sep24(mix, chunk=60 * SR):
            # causal model, so long films are processed in 60 s pieces (state restarts at each piece)
            n = mix.shape[-1]
            x = torch.nn.functional.pad(mix, (0, -n % chunk))
            outs = [model(x[None, i:i + chunk].to(dev))[0].cpu() for i in range(0, x.shape[-1], chunk)]
            return torch.cat(outs, -1)[:, :n]
        res = run(sep24=sep24, name=run_dir.name)
        (RESULTS / f"student_{run_dir.name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
