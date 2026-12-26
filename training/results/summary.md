## Summary

**Design A was chosen. Extension v0.3.1 ships A1x: design A at 1× size, retrained on all 650 clips in fp32.**

Size and core sweep (design A, 650 clips, fp32, 20k steps; dialogue SI-SDR in dB; native CPU time per 16 ms hop):

| model | params | ms/hop | DnR EN | DnR DE | DnR Indic | films, stems summed | films, released mix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A (v0.3.0, 220 clips, bf16) | 147K | 1.0 | 5.32 | 4.90 | 8.47 | 2.96 | −3.45 |
| A1x (v0.3.1) | 147K | 0.9 | 5.29 | 5.29 | 8.77 | 3.65 | −3.31 |
| A2x | 285K | 1.2 | 5.70 | 5.79 | 9.00 | 3.71 | −3.04 |
| A4x | 556K | 1.5 | 6.01 | 5.87 | 9.32 | 3.81 | −2.93 |
| T1x (transformer core) | 118K | 1.6 | 4.51 | 4.47 | 7.93 | 3.69 | −2.90 |
| T2x (transformer core) | 270K | 2.0 | 5.05 | 5.17 | 8.43 | 3.70 | −2.74 |

- Three times more training data gave most of the gain on real films (+0.7 dB, stems summed) at no extra cost.
- Each doubling of size adds about 0.3 dB. The transformer core is worse on DnR, slightly better on released
  film mixes, and about 1.6× slower at similar compute. Neither justifies the extra CPU in the browser.
- WER differences between these models are within run-to-run noise (the unprocessed baseline itself moved by 1–2 points).

Original design comparison (A, B, C at equal compute, 220 clips):

- **All three run live in Firefox** within the 30–50 ms budget (43.6 ms), with no audio dropouts after start-up.
  They have the same size (~145K parameters) and the same compute (~370 MMAC/s).
- **B is dominated.** It is never the best on any test set, and it is not cheaper than C.
- **C** (one shared network) is best on the synthetic DnR sets: English, German, and the unseen Indic languages.
  It is also the cheapest to run: 8.1% of one core in WebAssembly, and about +19% of a core in Firefox including Web Audio routing.
- **A** (three specialists) is best on **real films**:
  - Stems summed: mean SI-SDR 2.97 dB vs 2.48 dB for C, and dialogue 2.96 dB vs 1.75 dB.
  - Released mix: −5.25 vs −5.57 dB.
  - German clear-voice remix WER: 53.4% vs 57.8% for C.
  - It costs 11.4% of a core in WASM, and about +23% in Firefox.
- **All students are far behind the teacher**, by about 5 dB on DnR and about 4.5 dB on real films. That is expected at roughly 1/250 of its size.
  Their dialogue estimate alone is not easier for Whisper to transcribe than the original mix: English WER is 42–43% vs 40.7%.
  The clear-voice remix, which is what users actually hear, does lower WER: English 37–38% vs 40.7%, German 53–58% vs 58.1%.
  Whisper varies by a few points between runs, so small WER differences are within noise.
- **Real films are much harder than DnR for everyone**, the teacher included. On released mixes, mastering and ducking change the stems,
  so absolute SI-SDR numbers there are low for all systems. Compare systems against each other, not against zero.

Next steps:
- Teacher-labelled Creative Commons films, which should help most on real films.
