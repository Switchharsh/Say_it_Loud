# Design notes

What the extension is meant to do, and the main technical choices behind it.

## Requirements

- Make dialogue in browser video easier to hear by letting the listener set dialogue, music and effects separately.
- Process live, with a total delay of 30–50 ms. Achieved: 43.6 ms.
- Use as little CPU as possible, both while idle and while playing.
- Run entirely on the user's device. No audio or data leaves the browser.
- Firefox first, then Chrome, from one codebase.

## Audio path

- The page's `<video>`/`<audio>` element is routed through Web Audio (`createMediaElementSource`). Firefox has no tab-capture API.
- The audio context runs at 48 kHz. Stereo is split into mid and side channels, and only the mid channel is separated.
- `engine/dsp.js` resamples the mid channel 2:1 with a 47-tap half-band FIR filter, cuts it into 384-sample hops at 24 kHz and sends them to the model.
  It then recombines the stems with the user's gains:
  `out_mid = mid + up((g_d − 1)·D + (g_m − 1)·M + (g_e − 1)·E)`, `out_side = side · (g_m + g_e) / 2`.
  Only the gain differences are upsampled, so the mid channel above 12 kHz is never altered. The side channel is only scaled, never separated.
- The total delay is 2094 samples at 48 kHz (43.6 ms): the 32 ms model window, a 10.7 ms safety margin for the worker, and about 1 ms of filter delay.
  A hop whose result misses the deadline plays unprocessed.
- The model runs in a module worker inside a hidden extension iframe. The worklet sends hops to the worker over a
  `MessageChannel`, so the page never handles the audio data. If AudioWorklets are blocked, a ScriptProcessor runs the same DSP code.
- The audio context is suspended while all media on the page is paused.

## Model

- **Three stems:** dialogue, music, effects. Mono, 24 kHz.
- **Architecture:** causal GTCRN-style separator, one network per stem ("design A", 147K parameters, 370 M MAC/s).
  Two alternatives with the same budget were trained and compared:
  - B: two networks plus a residual effects stem;
  - C: one shared network with three outputs.

  B was never the best. C scored slightly higher on synthetic DnR data, but A scored higher on real films (dialogue 3.0 vs 1.8 dB), so A was chosen.
  See [training/results](../training/results/README.md).
- **Teacher:** Bandit v2, all three stems. Students learn from a mix of ground truth and teacher outputs.
- **Data:** Divide and Remaster v3, English and German. Creative Commons films labelled by the teacher are planned.
- **Precision:** fp32. fp16 weights halve the download but run 15–35% slower in ONNX Runtime Web (WebAssembly has
  no fp16 arithmetic), and int8 was slower still. fp8 has no browser support.
- **Runtime:** ONNX Runtime Web, WebAssembly, one thread. The STFT and inverse STFT are part of the ONNX graph, so the browser only moves audio.

## Controls

- Three sliders: dialogue −12…+12 dB; music and effects off…+6 dB.
- Presets (dialogue / music / effects, in dB):
  - Normal: 0 / 0 / 0
  - Clear voice: +6 / −6 / −6
  - Night: +3 / −12 / −9
  - Hearing support: +9 / −15 / −12
- *Hear original* (A/B comparison), and *Always turn on for this site*.

## Evaluation

- **Metrics:** SI-SDR and ESTOI per stem; Whisper word error rate (English, German); CPU time per hop; CPU use in Firefox.
- **Baselines:** no processing, and the Bandit v2 teacher.
- **Test sets:**
  - DnR v3 validation clips (English, German, Indic).
  - CineAudioDB real films (not used for training): the sum of stems, and the released mix aligned to the stems.

## Planned

- Larger students: a size sweep at 2× and 4× compute, and a transformer-based core.
- Creative Commons films labelled by the teacher, to close the gap on real films.
- Hindi.
- Chrome build.
- Automatic mode that sets the levels from the measured dialogue-to-background ratio.
