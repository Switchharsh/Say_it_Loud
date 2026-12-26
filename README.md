# Say it Loud

A Firefox extension that makes dialogue in browser video easier to hear. A small neural network separates the
audio of a playing video into **dialogue, music and effects**, and you set the level of each.

- Runs locally on the CPU. No audio leaves the browser, and no data is collected.
- Fixed delay of 44 ms.
- About 20% of one CPU core while a video plays, and nothing measurable while paused.

## Install

- **Firefox Add-ons:** listing to follow.
- **From source:** open `about:debugging#/runtime/this-firefox`, click *Load Temporary Add-on…* and select
  `extension/manifest.json`.

Play a video, click the toolbar icon, and press *Turn on for this tab*. The sliders set dialogue, music and effects in dB;
*Hear original* switches between processed and unprocessed audio. *Always turn on for this site* remembers the choice
(Firefox asks for permission for that site).

## How it works

```
<video>/<audio> ─► Web Audio ─► mid + side ─► AudioWorklet ──16 ms hops──► model worker (ONNX Runtime, WebAssembly)
                                                   ▲                               │
                                                   └──── dialogue, music, effects ─┘
out_mid  = mid + (g_d − 1)·dialogue + (g_m − 1)·music + (g_e − 1)·effects
out_side = side · (g_m + g_e) / 2
```

- Firefox has no API to capture a tab's audio, so the extension routes the page's media element through Web Audio.
- Only the mid channel is separated, at 24 kHz. The worklet resamples 48 ↔ 24 kHz with a half-band FIR filter, and content above 12 kHz passes through unchanged.
- The three stems sum to the input, so with all sliders at 0 dB the output equals the input.
- The model runs in a worker inside a hidden extension frame, connected to the worklet by a message channel. If a page blocks AudioWorklets, the same DSP code runs in a ScriptProcessor.
- A result that arrives too late is replaced by the unprocessed signal for that hop, so the audio never drops out.
- Nothing is injected into a page until the extension is turned on for it. The audio context is suspended while all media on the page is paused.

## Model

The separator is a causal GTCRN-style network with 147K parameters: one small network per stem (49K each).
It was distilled from Bandit v2 (37M parameters, offline) on 650 English and German clips from Divide and Remaster v3.
It processes one 16 ms hop at a time and keeps its state between hops. Its algorithmic latency is 32 ms; buffering
and resampling add 12 ms.

Dialogue SI-SDR in dB (higher is better):

| Test set | Unprocessed | Say it Loud | Bandit v2 (teacher) |
|---|---|---|---|
| DnR v3 English | −4.7 | 5.3 | 11.6 |
| DnR v3 German | −4.3 | 5.3 | 10.7 |
| Real films (CineAudioDB), sum of stems | −2.0 | 3.7 | 6.3 |
| Real films (CineAudioDB), released mix | −3.9 | −3.3 | −1.7 |

A remix with dialogue +6 dB and music and effects −6 dB lowers the Whisper word error rate in German (59.0% to
56.4%) but not measurably in English (39.5% to 39.8%); with 8–16 clips per language, differences of a few points
are within noise. Larger models (2×, 4×) and a transformer core gained less than 1 dB, so the 1× model is shipped.
The model is about 5 dB behind its teacher. The full evaluation is in
[training/results](training/results/README.md), and the weights are on Hugging Face (link to follow).

## Limitations

- Media served from another domain without CORS headers cannot be processed. The extension skips such players instead of muting them.
- DRM-protected streams (e.g. Netflix) cannot be processed.
- Players inside cross-origin iframes are not handled yet.
- If Firefox refuses a 48 kHz audio context, audio passes through unprocessed.
- Firefox only for now. A Chrome version is planned.

## Repository

```
extension/      the Firefox extension (Manifest V3)
  engine/       DSP core (dsp.js), AudioWorklet, model worker
  models/       exported model (ONNX) and its catalog
  lib/ort/      ONNX Runtime Web 1.31.1, unmodified
training/       data preparation, teacher, student, training, evaluation, export
  results/      evaluation results
docs/           design notes and references
```

- [Training pipeline](training/README.md)
- [Design notes](docs/design.md)
- [References](docs/research.md)

To build the store package: `cd extension && npx web-ext build`.

## Licence

- Code: Apache 2.0 ([LICENSE](LICENSE)).
- Model weights (`extension/models/*.onnx`): CC BY-SA 4.0, because they were trained on outputs of Bandit v2 and on
  Divide and Remaster v3, which are both CC BY-SA 4.0. See [extension/models/LICENSE.md](extension/models/LICENSE.md).
- ONNX Runtime Web: MIT.
