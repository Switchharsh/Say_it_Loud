"""Export the streaming step to ONNX and benchmark it on the CPU like the browser would run it.

  python -m sil.export RUN_DIR [--out DIR]     (RUN_DIR/best.pt; random weights if RUN_DIR is A/B/C)

Writes  <out>/<name>.fp32.onnx, .fp16.onnx (weights and compute in fp16, fp32 inputs/outputs) and .int8.onnx
(dynamic int8 quantisation of the matmuls/GRUs), checks each against PyTorch and reports, single-threaded:
  ms per 16 ms hop, real-time factor (RTF = compute time / audio time) and the share of one CPU core.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .stream import StreamingSeparator
from .student import HOP, SR, Separator, count_params


def build(run):
    p = Path(run)
    if p.name in ("A", "B", "C", "A2", "A4", "T", "T2") and not (p / "best.pt").exists():
        return Separator(p.name).eval(), p.name
    from .train import load_student

    return load_student(p / "best.pt").eval(), p.name


def export(sep, path):
    st = StreamingSeparator(sep).eval()
    shapes = st.state_shapes(1)
    names = [f"s{i}" for i in range(len(shapes))]
    args = (torch.zeros(1, HOP), *[torch.zeros(s) for s in shapes])
    torch.onnx.export(st, args, str(path), input_names=["x", *names], output_names=["y", *[f"n{n}" for n in names]],
                      opset_version=17, dynamo=False)
    return st, shapes


def macs_per_second(sep):
    """Multiply-accumulates per second of audio, counted with forward hooks on one 1 s offline pass."""
    tot = [0]

    def conv(m, i, o):  # Conv2d weight (out, in/g, kh, kw); ConvTranspose2d weight (in, out/g, kh, kw)
        k = m.weight.shape[1] * m.weight.shape[2] * m.weight.shape[3]
        tot[0] += (o.numel() if isinstance(m, torch.nn.Conv2d) else i[0].numel()) * k

    def lin(m, i, o):
        tot[0] += o.numel() * m.in_features

    def gru(m, i, o):
        steps = i[0].shape[0] * i[0].shape[1]
        d = 2 if m.bidirectional else 1
        tot[0] += steps * d * 3 * m.hidden_size * (m.input_size + m.hidden_size)

    def fattn(m, i, o):  # scores + weighted sum over F x F
        N, Fq, d = i[0].shape
        tot[0] += 2 * N * Fq * Fq * d

    def tattn(m, i, o):  # scores + weighted sum over a window of W frames
        N, T, d = i[0].shape
        tot[0] += 2 * N * T * m.W * d

    from .student import FreqAttn, TimeAttn

    hs = []
    for m in sep.modules():
        if isinstance(m, FreqAttn):
            hs.append(m.register_forward_hook(fattn))
        elif isinstance(m, TimeAttn):
            hs.append(m.register_forward_hook(tattn))
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            hs.append(m.register_forward_hook(conv))
        elif isinstance(m, torch.nn.Linear):
            hs.append(m.register_forward_hook(lin))
        elif isinstance(m, torch.nn.GRU):
            hs.append(m.register_forward_hook(gru))
    with torch.no_grad():
        sep(torch.zeros(1, SR))
    for h in hs:
        h.remove()
    frames = SR // HOP + 1
    dft = frames * 2 * 768 * 385 * (1 + len(sep.nets))  # analysis DFT (re+im) + one synthesis per net
    return tot[0], tot[0] + dft


def bench(path, shapes, n=600):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    ins = [i.name for i in sess.get_inputs()]
    state = [np.zeros(s, np.float32) for s in shapes]
    x = (np.random.randn(1, HOP) * 0.1).astype(np.float32)
    for _ in range(50):
        out = sess.run(None, dict(zip(ins, [x, *state])))
        state = out[1:]
    t = time.perf_counter()
    for _ in range(n):
        out = sess.run(None, dict(zip(ins, [x, *state])))
        state = out[1:]
    ms = (time.perf_counter() - t) / n * 1000
    return ms


def compare(path, st, shapes, steps=100):
    """Max abs difference between ONNX and PyTorch streaming outputs over a random signal."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ins = [i.name for i in sess.get_inputs()]
    s_o = [np.zeros(s, np.float32) for s in shapes]
    s_t = [torch.zeros(s) for s in shapes]
    err, ref = 0.0, 0.0
    torch.manual_seed(1)
    with torch.no_grad():
        for _ in range(steps):
            x = torch.randn(1, HOP) * 0.1
            yo, *s_o = sess.run(None, dict(zip(ins, [x.numpy(), *s_o])))
            yt, *s_t = st(x, *s_t)
            err = max(err, float(np.abs(yo - yt.numpy()).max()))
            ref = max(ref, float(yt.abs().max()))
    return err, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(4)
    sep, name = build(a.run)
    out = Path(a.out or (Path(__file__).resolve().parents[1] / "exports"))
    out.mkdir(parents=True, exist_ok=True)
    fp32 = out / f"{name}.fp32.onnx"
    st, shapes = export(sep, fp32)
    (out / f"{name}.shapes.json").write_text(json.dumps([list(s) for s in shapes]))
    res = {"name": name, "variant": sep.variant, "params": count_params(sep)}
    res["mmac_per_s_model"], res["mmac_per_s_total"] = [round(v / 1e6, 1) for v in macs_per_second(sep)]

    from onnxconverter_common import float16

    import onnx

    m16 = float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True)
    fp16 = out / f"{name}.fp16.onnx"
    onnx.save(m16, str(fp16))

    from onnxruntime.quantization import QuantType, quantize_dynamic

    int8 = out / f"{name}.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)

    for tag, p in (("fp32", fp32), ("fp16", fp16), ("int8", int8)):
        try:
            err, ref = compare(p, st, shapes)
            ms = bench(p, shapes)
            res[tag] = {"size_kb": round(p.stat().st_size / 1024), "max_abs_err": round(err, 5), "ms_per_hop": round(ms, 3),
                        "rtf": round(ms / (HOP / SR * 1000), 4), "core_percent": round(100 * ms / (HOP / SR * 1000), 1)}
        except Exception as e:
            res[tag] = {"error": str(e)[:300]}
    print(json.dumps(res, indent=1))
    (out / f"{name}.bench.json").write_text(json.dumps(res, indent=1))
    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)
    (results / f"bench_{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
