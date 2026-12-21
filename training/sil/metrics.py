import numpy as np


def si_sdr(est, ref, eps=1e-8):
    est = est - est.mean()
    ref = ref - ref.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + eps)
    t = a * ref
    return 10 * np.log10((np.dot(t, t) + eps) / (np.dot(est - t, est - t) + eps))


def sdr(est, ref, eps=1e-8):
    return 10 * np.log10((np.dot(ref, ref) + eps) / (np.dot(est - ref, est - ref) + eps))


CAP_DB = 30.0  # a stem alone in the mix would otherwise score ~100 dB and dominate averages


def _shift_to(e, r, max_lag):
    """Shift e (circularly is fine for a 10 s segment and a few ms) to best match r within ±max_lag samples."""
    from scipy.signal import fftconvolve

    c = fftconvolve(e, r[::-1], mode="full")
    mid = len(r) - 1
    lag = int(np.argmax(np.abs(c[mid - max_lag: mid + max_lag + 1]))) - max_lag
    return np.roll(e, -lag)


def segment_scores(est, ref, sr, seg_s=10.0, min_rms_db=-50.0, max_lag_ms=0.0):
    """Median SI-SDR and SDR over fixed segments (each capped at 30 dB), skipping segments where the reference is silent.
    max_lag_ms > 0 aligns each estimate segment to its reference first (for mixes that drift against the stems)."""
    n = int(seg_s * sr)
    si, sd = [], []
    for i in range(0, min(len(est), len(ref)) - n + 1, n):
        r, e = ref[i:i + n], est[i:i + n]
        if 20 * np.log10(np.sqrt(np.mean(r ** 2)) + 1e-12) < min_rms_db:
            continue
        if max_lag_ms > 0:
            e = _shift_to(e, r, int(max_lag_ms * sr / 1000))
        si.append(min(CAP_DB, si_sdr(e, r)))
        sd.append(min(CAP_DB, sdr(e, r)))
    if not si:
        return float("nan"), float("nan"), 0
    return float(np.median(si)), float(np.median(sd)), len(si)
