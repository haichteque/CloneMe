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

### Full grid (Kaggle T4, 2026-11-06)

6 LibriSpeech speakers (3 F / 3 M) × 5 durations × 7 conditions × 5 sentences = **1,050 generations**, RTF 0.45.
Whisper `small.en`, UTMOS off. Real-vs-real SECS ceiling = 0.978.

![SECS vs duration](figures/secs_vs_duration.png)

**SECS by condition × reference length**

| condition | 3 s | 6 s | 10 s | 20 s | 30 s |
|---|---|---|---|---|---|
| clean | 0.899 | 0.902 | 0.925 | 0.894 | 0.912 |
| white 20 dB | 0.883 | 0.894 | 0.886 | 0.889 | 0.907 |
| white 10 dB | 0.822 | 0.838 | 0.838 | 0.859 | 0.850 |
| white 5 dB | 0.796 | 0.806 | 0.833 | 0.828 | 0.837 |
| babble 10 dB | 0.842 | 0.859 | 0.840 | 0.833 | 0.836 |
| telephone | 0.846 | 0.859 | 0.847 | 0.853 | 0.848 |
| white 10 dB + denoise | 0.864 | 0.854 | 0.849 | 0.851 | 0.853 |

![Condition summary](figures/condition_summary.png)

**Findings**

1. **Duration matters less than expected.** Averaged over conditions, 3 s → 30 s raises SECS by only +0.013,
   and SECS is within 0.01 of its best from **6 s**. On clean audio the differences between durations (±0.015) are
   about the size of the sampling noise. The gain from longer references is clearer only under heavy noise
   (5 dB: 0.796 → 0.837), where more audio helps average the noise out.
2. **Recording quality matters far more.** Compared with clean audio:
   - 20 dB SNR costs −0.015 SECS.
   - 10 dB white or babble noise costs −0.065.
   - 5 dB costs −0.087.
   - A telephone-band channel costs −0.056.
3. **Noise reduction helps a little.** Denoising a 10 dB reference recovers +0.013 SECS and removes the WER
   increase (0.071 vs 0.155 mean). It does not get back to clean quality.
4. **Intelligibility is robust.** Median WER is 0.00 in every condition. Means are pulled up by occasional
   hallucinated generations; for example, one 6 s / 10 dB output with WER > 0.5 accounts for that cell's 0.69.
5. **The speaker matters as much as the recording.** Clean-audio SECS ranges from 0.78 to 0.91 across speakers
   (σ ≈ 0.03 at 10 s). Some voices are inherently harder for zero-shot cloning.

**Practical guidance for users:** a quiet room matters more than a long recording. 10 s of clean speech beats 30 s
of noisy speech. If noise is unavoidable, use a longer sample and enable noise reduction.

### Urdu (2026-11-06, local CPU, one real user's voice)

XTTS-v2 has no Urdu. Two routes were compared on the same 11.5 s reference with one Urdu sentence. Both were scored
by multilingual Whisper-small forced to Urdu (CER against the Urdu text) and by SECS against the user's reference:

| Route | CER (Urdu) | SECS |
|---|---|---|
| **XTTS-v2 Hindi mode, text in Devanagari** | **0.03** | **0.821** |
| MMS Urdu VITS (Meta) → OpenVoice v2 voice conversion | 0.11 | 0.750 |
| MMS Urdu VITS, no conversion (not the user's voice) | 0.07 | 0.672 |

The Hindi route won on both measures, and its similarity matches the user's English clone (0.833). It was built
into the app with an offline transliterator, `myvoice/urdu.py`.

**Transliterator accuracy** was measured as Devanagari CER against hand-written references, ignoring spacing:

| Set | Lexicon + rules | Rules only |
|---|---|---|
| 30 sentences used to refine the lexicon | 1.4% | 15.1% |
| **15 held-out sentences (never tuned on)** | **4.5%** (5.0% before generic stem/suffix handling) | 15.9% |

The remaining errors are mostly unwritten short vowels (والد → वालद) and و/ی ambiguity (روز → रूज़). Several are
spelling-only and sound the same when read as Hindi (गरमी/गर्मी).

**Run-on generation.** In 4 of 12 generations, the Hindi model kept babbling extra syllables after the sentence.
The words of the sentence itself were correct, and hand-written Devanagari did the same. Two fixes:

1. **"." instead of "।"** at sentence ends. On the same 12 generations, runaways dropped from 4 to 1. Over 30
   generations (15 held-out × 2 seeds, app defaults) the runaway rate was **13%**, median Urdu CER 5.6%, and
   mean SECS 0.812.
2. **Whisper run-on guard** (`myvoice/verify.py`). Each segment is transcribed in Hindi. A transcript/text
   length ratio above 1.4 triggers regeneration with a new seed, up to 2 retries.
   - Confirmed runaways had ratios of 1.58–2.21; clean outputs were at 0.92–1.23.
   - Two outputs that Urdu Whisper had called clean also had high ratios (1.52 and 3.00). Each was much longer
     than the same sentence with the other seed (6.6 s vs 4.5 s, 9.6 s vs 5.1 s), so they were probably
     runaways too.
   - On CPU the check costs about 10 s per sentence. It's on by default for Urdu and can be switched off.
   - **Result:** the 6 flagged generations were rerun with the same sentences and seeds, guard on.
     - #00, #06 and #13 came out clean.
     - Both #08 generations stopped running on. Their remaining CER of about 0.3 is pronunciation: ہمارے was
       heard as امارے, with the h dropped.
     - #12 ran on in all 3 attempts. It is the sentence whose transliteration was wrong (روز → रूज़,
       دوڑنے → दूड़ने), which suggests that transliteration errors make run-ons more likely.
     - Estimated run-on rate: about 13% → **about 3%**.
     - Cost on CPU: 80–170 s for a sentence that needs retries, against about 25 s normally.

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
