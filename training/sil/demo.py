"""Listening examples: for a few clips, write the original, each system's dialogue stem, and a "clear voice" mix
(dialogue +6 dB, music −6 dB, effects −6 dB) as 24 kHz WAV files.

  python -m sil.demo [OUT_DIR]      (default $SIL_WORK/demos)
"""
import sys

import numpy as np
import torch

from .audio import load_mono, save
from .evaluate import CINE, load_prep
from .paths import DATA, RUNS, WORK
from .student import SR
from .train import load_student

CLIPS = [("dnr_eng", DATA / "prep/eng/val/000003.npy", 0, 20), ("dnr_deu", DATA / "prep/deu/val/000002.npy", 0, 20),
         ("dnr_indic", DATA / "prep/inc/val/000004.npy", 0, 20),
         ("film03", CINE / "film_03/production_mix.flac", 120, 20), ("film05", CINE / "film_05/production_mix.flac", 60, 20)]
GAINS = torch.tensor([2.0, 0.5, 0.5])  # +6 / −6 / −6 dB


def main():
    out = WORK / "demos" if len(sys.argv) < 2 else __import__("pathlib").Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    models = {v: load_student(RUNS / v / "best.pt").eval() for v in "ABC" if (RUNS / v / "best.pt").exists()}
    for name, path, start, dur in CLIPS:
        if not path.exists():
            continue
        if path.suffix == ".npy":
            gt, teach = load_prep(path)
            mix = gt.sum(0)
        else:
            mix, teach = load_mono(path, SR), None
        a, b = start * SR, (start + dur) * SR
        mix = mix[a:b]
        peak = mix.abs().max().clamp_min(1e-4)
        save(out / f"{name}_0_original.wav", (mix / peak * 0.8).numpy(), SR)
        if teach is not None:
            save(out / f"{name}_teacher_dialogue.wav", (teach[0, a:b] / peak * 0.8).numpy(), SR)
        for v, m in models.items():
            with torch.no_grad():
                st = m(mix[None])[0]
            save(out / f"{name}_{v}_dialogue.wav", (st[0] / peak * 0.8).numpy(), SR)
            clear = (st * GAINS[:, None]).sum(0)
            save(out / f"{name}_{v}_clear_voice.wav", (clear / clear.abs().max().clamp_min(1e-4) * 0.8).numpy(), SR)
        print(name)
    print("written to", out)


if __name__ == "__main__":
    main()
