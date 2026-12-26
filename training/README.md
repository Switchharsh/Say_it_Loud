# Training the Say it Loud student

Everything needed to go from public data to the model that runs in the extension.
Large files (data, checkpoints, runs) live outside the repository in `$SIL_WORK` (default `~/Desktop/Projects/sil_work`).

## Setup
```bash
python3 -m venv $SIL_WORK/.venv && . $SIL_WORK/.venv/bin/activate
pip install torch torchaudio pytorch_lightning librosa omegaconf soundfile huggingface_hub onnx onnxruntime onnxscript onnxconverter-common
git clone https://github.com/kwatcharasupat/bandit-v2 $SIL_WORK/third_party/bandit-v2
# teacher weights: Bandit v2 "multi" checkpoint (CC BY-SA 4.0) -> $SIL_WORK/checkpoints/checkpoint-multi.ckpt
```

## Pipeline
| step | command | what it does |
|---|---|---|
| 1 | `bash scripts/download_data.sh` | CineAudioDB films 02–08 (real films, evaluation only) and a DnR v3 subset (EN train/val, DE, Indic) |
| 2 | `python -m sil.prep --watch` | runs the Bandit v2 teacher on each DnR clip, stores ground truth + teacher stems at 24 kHz as one int16 array |
| 3 | `python -m sil.train --variant A --name A1x --steps 20000 --amp 0 --train_list $SIL_WORK/train_list_v2.txt` | trains one student variant (see below); `--amp 0` trains in fp32 |
| 4 | `python -m sil.evaluate teacher` / `python -m sil.evaluate student $SIL_WORK/runs/A1x` | SI-SDR on DnR and CineAudioDB (linear and released mix) |
| 5 | `python -m sil.export $SIL_WORK/runs/A1x` | streaming ONNX export (fp32/fp16/int8), checked against PyTorch, CPU benchmark |
| 6 | `python -m sil.report` | collects everything into [results/README.md](results/README.md) |
| 7 | `python -m sil.install --default A1x --variants A1x` | exports the chosen run (here the released v0.3.1 model) to `extension/models/` (fp32) |

## Files
- `sil/student.py`: the student network (GTCRN-style, causal), the dual-path GRU and transformer cores, and the variants
- `sil/stream.py`: the same network, one 16 ms hop at a time with explicit state (what the browser runs); `python -m sil.stream` checks it matches the offline model
- `sil/teachers.py`: Bandit v2 wrapper (48 kHz, overlap-add)
- `sil/prep.py`, `sil/train.py`, `sil/evaluate.py`, `sil/export.py`, `sil/report.py`: pipeline steps above
- `sil/metrics.py`: SI-SDR / SDR over 10 s segments, silent references skipped
- `sil/wer.py`: Whisper word error rate of dialogue estimates and remixes
- `sil/demo.py`: writes listening examples

## Variants
| variant | networks | core | width (channels / GRU) | parameters | compute (M MAC/s) |
|---|---|---|---|---|---|
| A | three specialists: dialogue, music, effects | dual-path GRU | 24 / 48 | 147K | 369 |
| B | two specialists: dialogue, music; effects = mix − dialogue − music | dual-path GRU | 30 / 60 | 149K | ~370 |
| C | one shared network with three outputs | dual-path GRU | 42 / 84 | 144K | ~370 |
| A2 | as A | dual-path GRU | 34 / 68 | 285K | 724 |
| A4 | as A | dual-path GRU | 48 / 96 | 556K | 1417 |
| T | as A | dual-path transformer | 28 | 118K | 342 |
| T2 | as A | dual-path transformer | 44 | 270K | 755 |

A, B and C were compared on identical data and steps; A was chosen and is the released model. A2, A4, T and T2 are
the size and architecture sweep on the 650-clip set, trained in fp32.

The transformer core replaces each dual-path GRU block with attention across the 41 frequency positions of a frame
(learned position embedding) and causal attention over the last 32 frames (0.5 s) with a learned bias per time offset.
In streaming it keeps the last 31 keys and values as state.

## Implementation details
- **Student network:** GTCRN-style.
  - STFT: 32 ms window, 16 ms hop at 24 kHz.
  - Bands: 97 linear bins below 3 kHz plus 64 ERB bands above.
  - Feature extraction: subband feature unfolding, then a conv encoder.
  - Time modelling: causal dilated time convolutions, then two dual-path GRU blocks. These are bidirectional across frequency and causal across time.
  - Output: bounded complex masks, then mixture consistency (A, C) or a residual stem (B).
- **Loss:** thresholded negative SNR (τ = 1e-3 of the mixture) plus 10 × multi-resolution STFT magnitude loss, with three resolutions.
  - On original DnR mixes: 0.5 × ground truth + 0.5 × teacher.
  - On random remixes (stems from three different clips, ±6 dB): ground truth only.
  - Remix probability: 0.5.
- **Training setup:**
  - Batches: 8 × 4 s continuous segments, overall level randomised between −12 and +6 dB.
  - Optimiser: AdamW, learning rate 2e-3 with 500 warm-up steps, then cosine decay.
  - Budget: 20,000 steps. A, B and C used bf16 autocast; later runs use fp32 (`--amp 0`).
  - Checkpoint: the best mean validation SI-SDR is kept.
- **Training data:** the A/B/C comparison used 220 clips (135 English, 85 German, about 60 s each), frozen in `train_list_v1.txt` so all variants see identical data. The size and transformer sweep and the released model use `train_list_v2.txt`, all 650 prepared clips (400 EN + 250 DE).
  - DnR v3 public mirrors only ship some splits: English train/val/test, German val/test, Indic test.
  - German training clips therefore come from the remote "val" split (ids 100+). German validation clips come from remote "test".
  - Indic is evaluation only (Hindi is a later phase).
- **Evaluation on real films:** CineAudioDB films 02–08. These are not used for training, and the Blender films used in CineAudioDB are excluded from any future CC-film training data.
