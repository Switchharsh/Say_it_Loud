# Say it Loud

A browser extension that makes dialogue easier to hear in videos, live.
Turn speech up and the background (music, effects) down while a video plays.

The goal is a small AI model running inside the browser that separates dialogue, music and effects in real time.
A large, accurate model (Bandit v2) acts as the teacher for a tiny student model.

**Status: phase 0.** The audio pipeline and controls work, using a simple speech filter as a placeholder
for the AI model. Firefox first; Chrome later.

## Try it (Firefox)
1. Open `about:debugging#/runtime/this-firefox`
2. Click **Load Temporary Add-on…** and pick `extension/manifest.json`
3. Play a video (e.g. on YouTube), click the Say it Loud icon, then **Turn on for this tab**
4. Move the **Dialogue** and **Background** sliders; use **Hear original (A/B)** to compare

## How it works
Firefox has no API to capture a whole tab's audio, so the extension hooks the page's `<video>`/`<audio>` element
with the Web Audio API. The sound is split into mid (centre) and side. A speech estimator finds the dialogue in the
mid channel, and the output is rebuilt as `dialogue × dialogue gain + background × background gain`.
With both gains at 0 dB the output equals the original exactly.

Keeping CPU use low:
- Nothing is injected into a page until you turn it on (or chose "always on" for that site).
- The audio engine is suspended whenever all media on the page is paused.
- The background script only wakes on permission changes.

Known limits:
- Media served from another domain without CORS can't be processed (it would play as silence, so it's skipped).
- DRM services (e.g. Netflix) can't be processed.
- Players inside iframes from other sites are not handled yet.

## Repository
```
extension/   the browser extension (Manifest V3, Firefox first)
docs/        design decisions and research notes
```
- [Design decisions](docs/decisions.md): every design choice and the open questions
- [Research notes](docs/research.md): papers, models and links

## Roadmap
- [x] Phase 0: audio pipeline, sliders, presets, A/B, remember per site
- [ ] Phase 1: open-source model running live in the browser (ONNX Runtime Web)
- [ ] Phase 2: own student model distilled from Bandit v2 (EN + DE, later Hindi)
- [ ] Phase 3: evaluation (SI-SDR, ESTOI, Whisper WER, speed)
- [ ] Phase 4: Firefox Add-ons, then Chrome Web Store, Hugging Face demo

## Licence
Code: Apache 2.0. Note: Bandit v2 weights are CC BY-SA 4.0; models trained with them may have to follow those terms.
