# Say it Loud

A browser extension that makes dialogue easier to hear in videos, live.
A small AI model running inside the browser separates **dialogue, music and effects** in real time,
so you can turn the voices up and the music or effects down while a video plays.

A large, accurate model (Bandit v2, 37M parameters) is the teacher; the student that runs in the browser has about
145K parameters, runs with a fixed 43.6 ms delay, and uses ONNX Runtime Web (WebAssembly) on one CPU core.

**Status:** working prototype. The extension runs the trained student live in Firefox. Three student designs
(A, B, C) were trained and compared; see [training/results](training/results/README.md). Firefox first; Chrome later.

## Try it (Firefox)
1. Open `about:debugging#/runtime/this-firefox`
2. Click **Load Temporary Add-on…** and pick `extension/manifest.json`
3. Play a video (e.g. on YouTube), click the Say it Loud icon, then **Turn on for this tab**
4. Move the **Dialogue**, **Music** and **Effects** sliders; use **Hear original (A/B)** to compare

## How it works
```
<video>/<audio> ─► Web Audio ─► mid (centre) + side ─► AudioWorklet ──16 ms hops──► model worker (ONNX, WASM)
                                                           ▲                            │
                                                           └──── dialogue, music, effects ┘
out_mid = mid + (gd−1)·dialogue + (gm−1)·music + (ge−1)·effects        out_side = side · (gm+ge)/2
```
- Firefox has no API to capture a whole tab's audio, so the extension hooks the page's media element with Web Audio.
- Only the mid (centre) channel goes through the model, at 24 kHz. The worklet resamples 48 kHz ↔ 24 kHz with a half-band filter.
- The model is a causal GTCRN-style network that runs one 16 ms hop at a time and keeps its memory between hops.
- Its three stems add up to its input, so with all sliders at 0 dB you hear the original exactly. Content above 12 kHz passes through untouched.
- The model runs in a worker inside a hidden extension frame. The worklet and the worker talk over a direct
  message channel, so the page never touches the audio data. If a page blocks worklets, the same code runs as a
  ScriptProcessor on the main thread instead.
- If a model result arrives late, those few milliseconds play unprocessed; the audio never drops out.

Keeping CPU use low:
- Nothing is injected into a page until you turn it on, or choose "always on" for that site.
- The audio engine, and with it the model, is suspended whenever all media on the page is paused. This adds no measurable CPU when paused.
- While playing, measured in Firefox: about +6% of one core for routing audio through Web Audio and about +13% for the model (variant C).
  See [results](training/results/README.md).

Known limits:
- Media served from another domain without CORS can't be processed (it would play as silence, so it's skipped).
- DRM services (e.g. Netflix) can't be processed.
- Players inside iframes from other sites are not handled yet.
- The audio context runs at 48 kHz. If the browser refuses that rate, audio passes through unprocessed.

## Repository
```
extension/   the browser extension (Manifest V3, Firefox first)
  engine/    audio core (dsp.js), AudioWorklet, model worker
  lib/ort/   ONNX Runtime Web (MIT)
  models/    the exported student
training/    data, teacher, student, training, evaluation, export (see training/README.md)
docs/        design decisions, research notes, model selection guide
```
- [Design decisions](docs/decisions.md): every design choice and the open questions
- [Research notes](docs/research.md): papers, models and links
- [Training pipeline](training/README.md) and [results](training/results/README.md)

## Roadmap
- [x] Phase 0: audio pipeline, sliders, presets, A/B, remember per site
- [x] Phase 1: model running live in the browser (ONNX Runtime Web, AudioWorklet, worker)
- [x] Phase 2: own student distilled from Bandit v2 (EN + DE); three designs compared
- [x] Phase 3: evaluation (SI-SDR, ESTOI, Whisper WER, speed, CPU in Firefox)
- [ ] Next: pick the final design, train it on more data (CC films labelled by the teacher, Hindi), tune CPU
- [ ] Firefox Add-ons, then Chrome Web Store, Hugging Face model + demo, write-up

## Licence
Code: Apache 2.0. ONNX Runtime Web: MIT. Note: the Bandit v2 teacher weights are CC BY-SA 4.0, and the student
is trained on their outputs, so the student weights may have to follow those terms (to be checked before release).
