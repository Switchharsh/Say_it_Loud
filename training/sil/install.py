"""Export trained students to the extension: extension/models/<variant>.<precision>.onnx + models.json.

  python -m sil.install --default A --variants A [--precision fp32|fp16]

fp16 = fp16 weights with fp32 inputs/outputs (half the download; see results for the speed cost in WASM).
"""
import argparse
import json
from pathlib import Path

import onnx
import torch
from onnxconverter_common import float16

from .export import export
from .paths import RUNS
from .train import load_student

EXT = Path(__file__).resolve().parents[2] / "extension" / "models"
LABEL = {"A": "A", "B": "B", "C": "C"}
# Any other run name is labelled with the name itself.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--default", required=True)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--variants", nargs="+", default=["A", "B", "C"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    EXT.mkdir(parents=True, exist_ok=True)
    cat = {"default": a.default, "precision": a.precision, "models": {}}
    for old in EXT.glob("*.onnx"):  # the catalog is rewritten from scratch
        old.unlink()
    for v in a.variants:
        ck = RUNS / v / "best.pt"
        if not ck.exists():
            print("skip", v, "(no checkpoint)")
            continue
        sep = load_student(ck).eval()
        step = torch.load(ck, map_location="cpu")["step"]
        f32 = EXT / f"{v}.fp32.onnx"
        _, shapes = export(sep, f32)
        f = f32
        if a.precision == "fp16":
            f = EXT / f"{v}.fp16.onnx"
            onnx.save(float16.convert_float_to_float16(onnx.load(str(f32)), keep_io_types=True), str(f))
            f32.unlink()
        cat["models"][v] = {"name": LABEL.get(v, v), "file": f.name, "state_shapes": [list(s) for s in shapes], "step": step}
        print(v, f.name, f.stat().st_size // 1024, "KB")
    (EXT / "models.json").write_text(json.dumps(cat, indent=1) + "\n")


if __name__ == "__main__":
    main()
