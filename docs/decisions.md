# Design decisions

All design decisions in this project are made by the project owner. This file records them.
Status: ✅ decided · ❓ open (to discuss) · ⚠️ decided, but conflicts with another decision

## Scope
| # | Decision | Status |
|---|---|---|
| 1 | Today: audio pipeline + model + start training our own student | ✅ |

## Browser & audio
| # | Decision | Status |
|---|---|---|
| 2 | Chrome **and** Firefox, **Firefox first** | ✅ |
| 3 | Capture the whole tab | ⚠️ Firefox has no tab-capture API (see open question A) |
| 4 | Small look-ahead, about 30–50 ms total delay | ✅ |

## Model
| # | Decision | Status |
|---|---|---|
| 5 | Student architecture | ❓ Asked: how do the options differ beyond size? |
| 6 | Three stems: dialogue, music, effects | ⚠️ Teacher conflict (see open question B) |
| 7 | 24 kHz processing rate | ✅ (question about higher frequencies answered in chat) |
| 8 | Stereo: process the centre (mid) channel only | ✅ |

## Training
| # | Decision | Status |
|---|---|---|
| 9 | Teacher: Bandit v2, dialogue part only | ⚠️ Only gives dialogue; three stems need the full model (B) |
| 10 | Data: Creative Commons media labelled by the teacher + a DnR v3 subset | ✅ |
| 11 | Languages: English + German, later Hindi | ✅ |
| 12 | Learning: teacher + ground truth combined | ✅ |

## In the browser
| # | Decision | Status |
|---|---|---|
| 13 | ONNX Runtime Web on the CPU (WASM); asked what GPU would add | ✅ |
| 14 | Half precision (fp16) by default; benchmark lower precisions too | ✅ |
| 15 | Controls: separate dialogue and background sliders, auto mode, presets, remember per site, A/B button | ✅ |

## Evaluation
| # | Decision | Status |
|---|---|---|
| 16 | Metrics: SI-SDR, ESTOI, Whisper WER (EN + DE), speed (real-time factor, delay, CPU) | ✅ |
| 17 | Baselines: no processing, simple speech EQ, Bandit v2 offline, pretrained GTCRN / DeepFilterNet | ✅ |

## Sharing
| # | Decision | Status |
|---|---|---|
| 18 | Name: **Say it Loud** | ✅ |
| 19 | Licence: Apache 2.0 | ✅ |
| 20 | GitHub, website card, Hugging Face model + Space, **Firefox Add-ons first**, Chrome Web Store, write-up | ✅ |
| – | Minimal CPU use when idle and when active | ✅ requirement |

## Open questions

**A. Audio capture on Firefox.** Firefox has no API to capture a whole tab's audio. The only way is to hook
the page's `<video>`/`<audio>` element. This works on sites that stream with MSE (YouTube, Twitch, most
modern players) and same-site media. It does not work on media served from another domain without CORS,
or on DRM services. Options: (1) element hooking in both browsers (one codebase), (2) element hooking on
Firefox plus tab capture on Chrome. *Phase 0 uses element hooking, because it's the only option on Firefox.*

**B. Three stems vs a dialogue-only teacher.** The Bandit v2 ONNX export only outputs dialogue. Options:
(1) use the full Bandit v2 checkpoint (PyTorch, 252 MB, all three stems) as the teacher, (2) go back to two stems.

**C. Sliders with three stems.** Keep dialogue + background, or add separate music and effects sliders?

**D. Student architecture.** See the comparison in the chat and in `research.md`.

## Placeholders awaiting a decision
- Popup layout and styling
- Preset values (Normal 0/0, Clear voice +6/−6, Night +3/−12, Hearing support +9/−15 dB)
- Slider ranges (dialogue −12…+12 dB, background off…+6 dB)
- Placeholder speech estimator (150 Hz–5 kHz band-pass), which is also the "simple speech EQ" baseline
