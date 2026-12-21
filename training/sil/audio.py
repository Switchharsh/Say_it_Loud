import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF


def load_mono(path, sr):
    """Load a file, downmix to mid (L+R)/2, resample to sr. Returns float32 torch tensor (n,)."""
    x, fs = sf.read(str(path), dtype="float32", always_2d=True)
    x = torch.from_numpy(x.mean(axis=1))
    if fs != sr:
        x = AF.resample(x, fs, sr)
    return x


def save(path, x, sr):
    sf.write(str(path), np.asarray(x, dtype=np.float32), sr, subtype="PCM_16")
