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
| 4 | Small look-ahead, about 30–50 ms total delay | ✅ met: 43.6 ms in the browser (32 ms model window + 10.7 ms worker margin + 1 ms resampling) |

## Model
| # | Decision | Status |
|---|---|---|
| 5 | Student architecture: test three ~150K designs (A: 3 specialists × 50K, B: 2 specialists + rest, C: 1 shared) and pick the best / cheapest | ✅ tested, **pick pending** (open question E) |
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
| 13 | ONNX Runtime Web on the CPU (WASM); asked what GPU would add | ✅ implemented (AudioWorklet + worker, one thread) |
| 14 | Half precision (fp16) by default; benchmark lower precisions too | ⚠️ implemented as fp16 weights; WASM has no fp16 maths, so fp16 is 15–35% **slower** than fp32 and int8 is slower still (conflicts with minimal CPU; open question G) |
| 15 | Controls: **three sliders (dialogue, music, effects)**, auto mode, presets, remember per site, A/B button | ✅ three sliders, presets, remember, A/B work; auto mode not built yet |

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

**E. Which student design (A, B or C)?** All three are trained on identical data and steps.
Full numbers are in [training/results](../training/results/README.md). In short:
- B is dominated: never best on any test set, and not cheaper than C.
- C is best on the synthetic DnR sets and the cheapest: 8.1% of a core in WASM.
- A is best on real films (dialogue +1.2 dB over C) for about 3 more points of a core.

The extension ships all three with C as the provisional default. The temporary "Model (comparison)" switch in the
popup lets you compare them by ear. Listening examples are in `$SIL_WORK/demos`.
*Claude's recommendation:* A, because the product is for real videos and that is where A leads, but it is your call.

**F. CPU budget.** The ~145K-parameter students cost about 370 million multiply-adds per second, mostly in the GRUs
that run across 41 frequency positions (GTCRN, at 48K parameters, uses about 33 million). In Firefox, the extension adds about
+19 to +23% of one core while playing: about 6 points for Web Audio routing and the rest for the model. Options:
keep as is; make the network cheaper (fewer frequency positions or smaller GRUs) at some quality cost; or set a
target such as "under 10% of a core" and design to it.

**G. fp16 vs fp32 in the browser.** fp16 halves the download (2.7 MB vs 5.4 MB per model) but runs slower in
WebAssembly. Keep fp16 (decision 14) or switch the default to fp32 for lower CPU?

**H. Licence of the student weights.** The teacher's weights are CC BY-SA 4.0. Whether a student trained on its
outputs must also be CC BY-SA needs checking before release.

## Resolved
- **A.** Element hooking in both browsers, one codebase.
- **B.** Full Bandit v2 checkpoint as teacher (three stems).
- **C.** Three sliders: dialogue, music, effects (the music and effects sliders work once the model outputs three stems).

## Placeholders awaiting a decision
- Popup layout and styling
- Preset values (dialogue/music/effects dB): Normal 0/0/0, Clear voice +6/−6/−6, Night +3/−12/−9, Hearing support +9/−15/−12
- Slider ranges: dialogue −12…+12 dB, music and effects off…+6 dB
- Stereo side channel (mostly music and effects) follows the average of the music and effects gains
- The temporary "Model (comparison)" switch in the popup (remove once E is decided)

## Implementation choices (made by Claude, documented here for review)
- Engine runs in an AudioWorklet. The model runs in a worker inside a hidden extension frame, connected by a direct message channel. If a page blocks worklets, a ScriptProcessor fallback takes over.
- Audio context forced to 48 kHz, with half-band 2:1 resampling to the model's 24 kHz. Content above 12 kHz passes through unchanged.
- The worker gets a 10.7 ms safety margin. A late result plays the original for those samples instead of dropping audio.
- Training details (loss, data mix, steps, optimiser) are in [training/README.md](../training/README.md).
