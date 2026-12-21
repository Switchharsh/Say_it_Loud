"""Precompute training/validation arrays from DnR v3 clips.

For every downloaded clip (speech/music/sfx at 48 kHz) we
  1. build the mixture as the sum of the stems (DnR mixtures are additive),
  2. run the Bandit v2 teacher on the 48 kHz mixture,
  3. resample ground truth and teacher stems to 24 kHz mono,
  4. store one int16 array (6, N): rows 0-2 ground truth, rows 3-5 teacher, in STEMS order.
A shared scale is applied so the largest absolute value fits int16; the scale is irrelevant for training
because the mixture is recomputed from the stored stems.

Raw 48 kHz training clips are deleted after conversion to save disk (validation clips are kept).

Usage: python -m sil.prep [--watch]   (with --watch it keeps polling for newly downloaded clips)
"""
import argparse
import time

import numpy as np
import torch
import torchaudio.functional as AF

from .audio import load_mono
from .paths import DATA
from .student import SR, STEMS

PREP = DATA / "prep"


def clip_dirs():
    for d in sorted((DATA / "dnr").glob("*/*/*")):
        if all((d / f"{s}.flac").is_file() for s in STEMS):
            yield d


def out_path(d):
    lang, split, cid = d.parts[-3:]
    return PREP / lang / split / f"{cid}.npy"


def process(teacher, d):
    gt48 = [load_mono(d / f"{s}.flac", 48000) for s in STEMS]
    n = min(len(g) for g in gt48)
    gt48 = torch.stack([g[:n] for g in gt48])
    mix48 = gt48.sum(0)
    est = teacher.separate(mix48)
    t48 = torch.stack([est[s][:n] for s in STEMS])
    both = AF.resample(torch.cat([gt48, t48]), 48000, SR)
    peak = both.abs().max().clamp_min(1e-6)
    scale = min(1.0, 0.99 / float(peak))
    arr = (both * scale * 32767).round().clamp(-32768, 32767).to(torch.int16).numpy()
    p = out_path(d)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.rename(p)
    if d.parts[-2] == "train":  # disk is tight: the 24 kHz array holds everything training needs
        for s in STEMS:
            (d / f"{s}.flac").unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from .teachers import BanditTeacher

    teacher = BanditTeacher(device=a.device)
    while True:
        todo = [d for d in clip_dirs() if not out_path(d).exists()]
        for d in todo:
            t0 = time.time()
            try:
                process(teacher, d)
                print(f"{d.relative_to(DATA)} {time.time() - t0:.1f}s", flush=True)
            except Exception as e:  # a half-written download, retry later
                print(f"skip {d}: {e}", flush=True)
            torch.cuda.empty_cache()
        if not a.watch:
            break
        if (DATA.parent / "download.done").exists() and not todo:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
