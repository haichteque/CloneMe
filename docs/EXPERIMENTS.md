# Experiments: what makes a good reference recording?

This study asks how **recording duration** and **recording quality** affect **voice similarity** and
**speech quality**. This document describes the protocol implemented in `myvoice/eval/` and records the results.

## Research questions

1. How much reference audio does zero-shot XTTS-v2 need before similarity stops improving?
2. How do additive noise (white, babble) and channel degradation (telephone band) affect similarity,
   intelligibility and naturalness?
3. Does the app's noise-reduction preprocessing recover the quality lost to noise?
4. Does fine-tuning on a few minutes of a speaker beat zero-shot cloning?

## Protocol

**Speakers.**
- 6 LibriSpeech *test-clean* speakers (3 F / 3 M, chosen deterministically by id), plus any speakers in
  `data/my_voice/eval/`.
- For each speaker, whole utterances are split into a **reference pool** (≥ 32 s) and **held-out** speech (≥ 15 s).
- The model never sees the held-out speech.

**Reference construction.** For each duration *d* ∈ {3, 6, 10, 20, 30} s:
1. Crop the first *d* seconds of the pool.
2. Apply a condition.
3. Run the app's own preprocessing: trim, normalise to −20 dBFS, and denoise where the condition specifies it.

| Condition | Degradation |
|---|---|
| `clean` | none |
| `white_20dB`, `white_10dB`, `white_5dB` | Gaussian noise, mixed to the exact SNR over the clip |
| `babble_10dB` | 4 other test speakers summed at random offsets, 10 dB SNR |
| `telephone` | 300–3400 Hz band-pass and 8 kHz resample |
| `white_10dB_denoised` | `white_10dB`, then `noisereduce` spectral gating (the app's toggle) |

The noise is deterministic per (speaker, condition, duration), seeded with CRC32, so every model and sentence
sees identical references.

**Generation.**
- 5 fixed English test sentences: pangram, tongue-twister, numbers, everyday announcements.
- Temperature 0.7.
- Seed = base + sentence index, so a sentence's sampling is the same across conditions (paired design).

**Metrics.**
- **SECS**: cosine similarity of `microsoft/wavlm-base-plus-sv` x-vectors between the generated audio and the second
  half of the held-out speech. WavLM-SV is independent of XTTS's own speaker encoder, so the metric is not
  self-referential. The **real-vs-real** baseline (first half vs. second half of held-out speech) is the
  practical ceiling.
- **WER / CER**: Whisper (`small.en` on Kaggle, `base.en` locally) transcript vs. input text, both normalised
  with Whisper's English normaliser.
- **UTMOS**: UTMOS22-strong predicted MOS (1–5).
- **RTF**: compute seconds per second of audio.
- **Human MOS (optional)**: `listening_test.csv` holds blinded samples to rate 1–5 for naturalness and similarity.
  `listening_test_key.csv` un-blinds them.

**Reproduce.**
```powershell
python -m myvoice.eval.run --config myvoice/eval/configs/quick.yaml            # local smoke run
python scripts/kaggle_ops.py push eval --config default --wait                # full grid on a Kaggle T4
python -m myvoice.eval.report outputs/kaggle/eval/eval/full                   # rebuild charts/report
```

## Results

### Preliminary: local CPU smoke run (`quick` config)

2 LibriSpeech speakers (1089 M, 1221 F) × {3 s, 10 s} × {clean, white 10 dB} × 1 sentence, 8 generations.
This sample is too small for conclusions; it validates the pipeline and shows the expected direction of the effects.

| Condition | SECS @ 3 s | SECS @ 10 s | WER |
|---|---|---|---|
| clean | 0.918 | 0.941 | 0.00 |
| white 10 dB | 0.872 | 0.902 | 0.00 |
| *real vs. real* | | 0.978 | – |

- More reference audio helps: +0.026 mean SECS from 3 s to 10 s.
- 10 dB white noise costs about 0.04 SECS, but intelligibility is unaffected (WER 0 everywhere).
- Spearman ρ between the estimated reference SNR and SECS is 0.62.
- CPU real-time factor ≈ 3.5.

The same `quick` grid on a **Kaggle Tesla T4** (torch 2.11 + CUDA 13, Whisper `base.en`) gave:

| Condition | SECS @ 3 s | SECS @ 10 s | WER |
|---|---|---|---|
| clean | 0.938 | 0.935 | 0.00 |
| white 10 dB | 0.915 | 0.909 | 0.10 |

- RTF **0.47**, about 7× faster than the laptop CPU and faster than real time.
- The noise penalty reproduces.
- The 3 s vs 10 s difference does not reproduce: with one sentence per cell, XTTS sampling variance (GPU vs.
  CPU kernels) is as large as the duration effect. The full grid exists to average this out.

### Full grid (Kaggle T4)

_Pending: run `python scripts/kaggle_ops.py push eval --config default --wait`, then paste the key tables and
charts from `outputs/kaggle/eval/.../report.md` here._

### Zero-shot vs. fine-tuned

_Pending: needs recordings in `data/my_voice/finetune/` and `.../eval/me/`, then `push finetune` followed by
`push eval --with-finetuned`._

## Threats to validity

- SECS from a single encoder is a proxy. Pair it with the human listening test before drawing firm conclusions.
- LibriSpeech is read audiobook speech. Spontaneous speech and the user's own microphones may behave differently;
  this is why own recordings are included.
- The SNR estimate in the app's quality report is blind (frame-energy percentiles). It is useful for ranking
  recordings, but it is not a calibrated measurement.
- XTTS sampling is stochastic. Seeds make runs repeatable, and averaging over 5 sentences × 6+ speakers reduces
  variance.
