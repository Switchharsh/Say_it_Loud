"""Whisper word error rate on the dialogue (English and German DnR clips).

DnR has no human transcripts, so the reference transcript is Whisper's output on the clean dialogue stem.
We then transcribe (a) the input mix and (b) each system's dialogue estimate, and report WER against that reference:
lower = the dialogue is as understandable to a speech recogniser as the clean original.

  python -m sil.wer [RUN_DIR ...]     (teacher stems come from the prep arrays; students from RUN_DIR/best.pt)
"""
import json
import sys
from pathlib import Path

import jiwer
import numpy as np
import torch
import torchaudio.functional as AF

from .evaluate import RESULTS, dnr_val_clips, load_prep
from .student import SR

LANG = {"eng": "en", "deu": "de"}
norm = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.ReduceToListOfListOfWords()])


def main():
    import whisper

    from .train import load_student

    asr = whisper.load_model("small", device="cuda")
    students = {Path(p).name: load_student(Path(p) / "best.pt", "cuda").eval() for p in sys.argv[1:]}
    refs, hyps = {}, {}
    for lang, cid, p in dnr_val_clips():
        if lang not in LANG:
            continue
        gt, teach = load_prep(p)
        mix = gt.sum(0)
        sig = {"clean": gt[0], "mixture": mix, "bandit_v2": teach[0]}
        with torch.no_grad():
            for name, m in students.items():
                sig[name] = m(mix[None].cuda())[0, 0].cpu()
        for name, x in sig.items():
            x16 = AF.resample(x, SR, 16000).numpy().astype(np.float32)
            x16 = x16 / max(1e-4, np.abs(x16).max()) * 0.9
            text = asr.transcribe(x16, language=LANG[lang], fp16=True, condition_on_previous_text=False)["text"]
            if name == "clean":
                refs[(lang, cid)] = text
            else:
                hyps.setdefault(name, {})[(lang, cid)] = text
        print(lang, cid, flush=True)
    out = {}
    for name, h in hyps.items():
        for lang in LANG:
            keys = [k for k in h if k[0] == lang and refs[k].strip()]
            if keys:
                w = jiwer.wer([refs[k] for k in keys], [h[k] for k in keys], reference_transform=norm, hypothesis_transform=norm)
                out.setdefault(name, {})[lang] = round(100 * w, 1)
    print(json.dumps(out, indent=1))
    RESULTS.mkdir(exist_ok=True)
    prev = json.loads((RESULTS / "wer.json").read_text()) if (RESULTS / "wer.json").exists() else {}
    prev.update(out)
    (RESULTS / "wer.json").write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
