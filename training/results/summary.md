## Summary (written 2026-12-21, for choosing between A, B and C)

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

Next steps whichever design is picked:
- Train the chosen design on all 650 prepared DnR clips (400 EN + 250 DE, teacher labels done): `python -m sil.train --variant X --train_list $SIL_WORK/train_list_v2.txt`.
- Add teacher-labelled Creative Commons films (decision 10), which should help the real-film numbers most.
- Look at the CPU budget (open question F).
