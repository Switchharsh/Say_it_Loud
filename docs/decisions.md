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
| 3 | Hook the page's video/audio element in **both** browsers (one codebase). Firefox has no tab capture | ✅ (revised) |
| 4 | Small look-ahead, about 30–50 ms total delay | ✅ |

## Model
| # | Decision | Status |
|---|---|---|
| 5 | Student architecture | ❓ Being redone, see [model-selection.html](model-selection.html) |
| 6 | Three stems: dialogue, music, effects | ✅ |
| 7 | 24 kHz processing rate | ✅ (question about higher frequencies answered in chat) |
| 8 | Stereo: process the centre (mid) channel only | ✅ |

## Training
| # | Decision | Status |
|---|---|---|
| 9 | Teacher: **full** Bandit v2 checkpoint (all three stems) | ✅ (revised) |
| 10 | Data: Creative Commons media labelled by the teacher + a DnR v3 subset | ✅ |
| 11 | Languages: English + German, later Hindi | ✅ |
| 12 | Learning: teacher + ground truth combined | ✅ |

## In the browser
| # | Decision | Status |
|---|---|---|
| 13 | ONNX Runtime Web on the CPU (WASM); asked what GPU would add | ✅ |
| 14 | Half precision (fp16) by default; benchmark lower precisions too | ✅ |
| 15 | Controls: **three sliders (dialogue, music, effects)**, auto mode, presets, remember per site, A/B button | ✅ (revised) |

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

**D. Student architecture.** Being redone with [model-selection.html](model-selection.html).

## Resolved
- **A.** Element hooking in both browsers, one codebase.
- **B.** Full Bandit v2 checkpoint as teacher (three stems).
- **C.** Three sliders: dialogue, music, effects (the music and effects sliders work once the model outputs three stems).

## Placeholders awaiting a decision
- Popup layout and styling
- Preset values (Normal 0/0, Clear voice +6/−6, Night +3/−12, Hearing support +9/−15 dB)
- Slider ranges (dialogue −12…+12 dB, background off…+6 dB)
- Placeholder speech estimator (150 Hz–5 kHz band-pass), which is also the "simple speech EQ" baseline
