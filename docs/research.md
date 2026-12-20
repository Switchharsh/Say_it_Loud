# Research notes

## The task
Separate a finished film/TV mix into dialogue, music and effects ("cinematic audio source separation", CASS),
so the listener can rebalance them. Fraunhofer IIS does this for broadcast ("Dialog+").

- Torcoli et al., *Dialog+ in Broadcasting* (2021): https://arxiv.org/abs/2112.09494
- Halimeh, Torcoli, Habets, *ConcateNet* (2024): https://arxiv.org/abs/2408.08729
- *Predicting preferred dialogue-to-background loudness difference* (2023), basis for auto mode: https://arxiv.org/abs/2305.19100
- Petermann et al., *The Cocktail Fork Problem* (MRX, DnR dataset, 2022): https://github.com/merlresearch/cocktail-fork-separation
- Uhlich et al., *Sound Demixing Challenge 2023, Cinematic track*: https://arxiv.org/abs/2308.06981
- Watcharasupat et al., *Remastering Divide and Remaster* (DnR v3, multilingual, 2024): https://arxiv.org/abs/2407.07275
- *CineAudioGen*: real mixes duck music under speech, so stems don't sum to the mix (2026): https://arxiv.org/abs/2612.22588

## Teacher
- Bandit / Bandit v2: https://github.com/kwatcharasupat/bandit
- Bandit v2 dialogue-only ONNX (80 MB, 48 kHz, CC BY-SA 4.0): https://huggingface.co/rostrumstudios/bandit-v2

## Student candidates
| Model | Params | Compute | Rate | Code | Key ideas |
|---|---|---|---|---|---|
| GTCRN | 48K | 0.033 GMAC/s | 16 kHz | MIT | ERB band compression, subband features, grouped dual-path GRU, temporal attention |
| UL-UNAS | 171K | 0.035 GMAC/s | 16 kHz | yes | U-Net blocks chosen by architecture search, no look-ahead |
| Causal TFC-TDF U-Net + GRU + deep filter | 131K | 1.9 GMAC/s | 44.1 kHz | no | time-frequency convs + fully connected over frequency, GRU, complex FIR "deep filter", look-ahead knob |
| DeepFilterNet3 | ~2M | ~0.35 GMAC/s (v1) | 48 kHz | yes | two stages: ERB gains for the envelope + deep filter for low-frequency harmonics |
| LiteCASS | 1.06M | 0.72 GMAC/s | stereo | no | subband folding, cascade: U-Net 1 = dialogue, U-Net 2 = music vs effects |
| RT-STT | 383K | ? | 44.1 kHz | ? | single-path causal TFC-TDF U-Net, quantisation |

Links: GTCRN https://github.com/Xiaobin-Rong/gtcrn · UL-UNAS https://arxiv.org/abs/2503.00340 ·
DSP paper https://arxiv.org/abs/2609.12201 · DeepFilterNet2 https://arxiv.org/abs/2205.05474 ·
LiteCASS https://arxiv.org/abs/2609.23453 · RT-STT https://arxiv.org/abs/2511.13146

## Distillation
- No published distillation of a CASS model into a real-time student found (a gap).
- Non-causal teacher → causal student works for speech enhancement (cross-network KD, IEEE SPL 2024).
- Pseudo-label distillation at scale: Distil-Whisper https://arxiv.org/abs/2311.00430
- Heavy separator ensemble distilled into real-time students: MoXaRt https://arxiv.org/abs/2603.10465
- Streaming lessons (DSP paper): train on continuous context (chunk-trained models collapse in streaming); prefer GRU over LSTM.

## Evaluation
- Objective intelligibility metrics overestimate enhanced speech: https://www.researchgate.net/publication/384278047
- Clarity Challenge (HASPI/HASQI): https://arxiv.org/abs/2311.14490
