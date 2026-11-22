# MyVoice AI – Your Voice, Your Words

A personalised **voice-cloning** web app. Upload 10–30 seconds of your voice and type any text: the pretrained
generative speech model **XTTS-v2** synthesises that text in your voice, *zero-shot* (no training needed).
The app is **English-only**. An optional **fine-tuning** pipeline (Kaggle GPU) goes beyond the
zero-shot, pretrained-weights core; see [docs/ETHICS.md](docs/ETHICS.md) for what that means for consent and
retention.

The project also includes an experiment suite that measures how recording **length** and **quality** affect the
cloned voice.

| Stack | Role |
|---|---|
| Python 3.10–3.13 | application, experiments |
| [coqui-tts](https://github.com/idiap/coqui-ai-TTS) 0.28 · XTTS-v2 | pretrained multilingual voice-cloning TTS |
| PyTorch | model execution (CPU locally, CUDA on Kaggle) |
| Gradio 6 | web interface |
| Librosa · soundfile · noisereduce | audio loading, validation, preprocessing |
| WavLM-SV · Whisper · UTMOS | objective evaluation (similarity, intelligibility, naturalness) |
| Kaggle (T4 GPU) | experiments, fine-tuning, GPU-hosted app |

## How it works

```
voice sample ─► validate & analyse ─► preprocess ──────► XTTS speaker conditioning ─┐
 (upload/mic)    duration, SNR,        trim, loudness,    · speaker embedding (d-vector)  │
                 clipping, speech %    optional denoise   · GPT style latents            ▼
text ─► normalise & sentence-chunk (≤240 chars) ─────────► XTTS GPT decoder → HiFi-GAN ─► 24 kHz WAV
                                                          (autoregressive audio tokens)   + "AI-generated" tag
```

XTTS-v2 does not just read text aloud. A GPT-style decoder generates audio tokens *conditioned on latents taken from
your recording*, and a HiFi-GAN vocoder conditioned on your speaker embedding turns them into a waveform. As a result
the timbre, accent and speaking style follow the reference speaker.

## Quick start (local, CPU)

```powershell
uv venv .venv --python 3.13            # or: python -m venv .venv
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv -r requirements.txt -r requirements-eval.txt
uv pip install --python .venv -e . --no-deps
copy .env.example .env                 # then edit: Kaggle credentials, COQUI_TOS_AGREED=1
.venv\Scripts\python -m myvoice.app    # http://127.0.0.1:7860
```

The first run downloads XTTS-v2 (≈1.9 GB) into the Hugging Face cache. Expect about 3–4 s of compute per second of
audio on a laptop CPU. On a Kaggle T4 it is faster than real time.

**Command line**

```powershell
python -m myvoice.cli analyze my_voice.wav                       # quality report
python -m myvoice.cli synth --consent --ref my_voice.wav --text "Hello there!" --out hello.wav
python -m myvoice.cli synth --consent --ref my_voice.wav --text-file script.txt --ckpt my-voice   # fine-tuned
python -m myvoice.cli models
```

## The web app

1. **Your voice.** Upload or record a sample. A live quality report shows the duration, estimated SNR, clipping
   and silence, and warns when the sample is too short, noisy, quiet or clipped. An optional *Reduce background
   noise* toggle is available.
2. **Your words.** Up to 1,000 characters, in English.
3. **Advanced settings.** Pick the model (pretrained, or any fine-tuned checkpoint in `models/finetuned/`),
   expressiveness, speed and seed.
4. **Consent.** Generate stays disabled until you confirm the voice is yours or you have permission.
5. **Listen and download.** The WAV is tagged as AI-generated in both its filename and its RIFF metadata.

## Kaggle (GPU): experiments, fine-tuning, hosted app

Put your credentials in `.env`: `KAGGLE_USERNAME` plus `KAGGLE_KEY`, or `KAGGLE_API_TOKEN`. Your Kaggle account
must be phone-verified for GPU and internet access.

```powershell
python scripts/kaggle_ops.py check                 # verify credentials
python scripts/kaggle_ops.py upload-src            # code -> private dataset <you>/myvoice-src
python scripts/kaggle_ops.py upload-voice          # data/my_voice -> private dataset <you>/myvoice-recordings (optional)

python scripts/kaggle_ops.py push eval --config default --wait          # full experiment grid (~1–2 h on T4)
python scripts/kaggle_ops.py push finetune --name my-voice --epochs 10 --wait   # checkpoint -> models/finetuned/my-voice
python scripts/kaggle_ops.py push eval --with-finetuned --name my-voice --speaker me --wait   # zero-shot vs fine-tuned
python scripts/kaggle_ops.py push app [--with-finetuned]                # then open the link, Run All, use the gradio.live URL
```

### Optional: accent fine-tune on Pakistani-accented English (`my-voice-pk`)

Continues from an existing fine-tuned checkpoint and mixes your own recordings back in so your voice is kept.
Data comes from public corpora (see [docs/ETHICS.md](docs/ETHICS.md) for licences; non-commercial use only):

```powershell
python scripts/fetch_pk_corpus.py saa                 # Speech Accent Archive, Pakistan-born speakers (CC BY-NC-SA)
python scripts/fetch_pk_corpus.py urdu --max-hours 2  # UrduSpeech Pakistani-accented English subset (CC BY)
python scripts/fetch_pk_corpus.py cv --dir <extracted Common Voice en>   # optional; South-Asian accent, CC0
python scripts/fetch_pk_corpus.py summary             # hours and speakers per source

python scripts/kaggle_ops.py upload-src
python scripts/kaggle_ops.py upload-corpus            # data/pk_corpus -> private dataset <you>/myvoice-pk
python scripts/kaggle_ops.py upload-models --name my-voice   # base checkpoint -> <you>/myvoice-models
python scripts/kaggle_ops.py push finetune --name my-voice-pk --base my-voice --corpus --repeat-own 4 --epochs 4 --wait
```

Re-run `upload-src` after any code change. The notebooks are generated from `kaggle/notebooks.py`;
`python kaggle/notebooks.py` writes inspectable copies to `kaggle/<kind>/notebook.ipynb`.

## Your own recordings

```
data/my_voice/
  eval/<name>/*.wav       ≥ 47 s of clean speech per speaker (32 s reference pool + ≥ 15 s held out)
  finetune/*.wav          5–20 minutes of clean speech (any length per file; Whisper segments it)
```

WAV, FLAC, OGG and MP3 load without FFmpeg. m4a/webm need FFmpeg on PATH. See `data/my_voice/README.md`.

## Experiments

`python -m myvoice.eval.run --config myvoice/eval/configs/quick.yaml` runs locally; the `default` config is meant
for Kaggle. The grid is speakers × reference length (3, 6, 10, 20, 30 s) × condition (clean; white noise at 20, 10
and 5 dB; babble at 10 dB; telephone band; 10 dB + denoise) × 5 sentences. Metrics:

- **SECS**: speaker similarity against *held-out* real speech, using an independent encoder (WavLM-SV).
- **WER/CER**: Whisper transcription error rate.
- **UTMOS**: predicted naturalness.
- **RTF**: real-time factor.

The run writes `results.csv` (resumable), `report.md`, charts and a blinded `listening_test.csv` for human MOS
ratings. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Tests

```powershell
python -m pytest            # 37 fast tests (no model download)
python -m pytest -m slow    # real XTTS clone of a LibriSpeech speaker: checks WER < 0.3 and similarity
```

## Project layout

```
myvoice/        audio.py · text.py · engine.py · app.py · cli.py · disclosure.py · compat.py · config.py
  eval/         datasets.py · degrade.py · metrics.py · run.py · report.py · configs/{default,quick}.yaml
  finetune/     prepare.py (Whisper segmentation) · train.py (GPT fine-tune + compact export)
kaggle/         notebooks.py (templates) + rendered app/eval/finetune notebooks
scripts/        kaggle_ops.py
tests/          unit tests + slow integration test
docs/           EXPERIMENTS.md · ETHICS.md
```

## Licence and commercial use

The code in this repository is yours. **The XTTS-v2 weights are under the
[Coqui Public Model License](https://coqui.ai/cpml), which permits non-commercial use only.** Setting
`COQUI_TOS_AGREED=1` means you accept it. A free-tier/subscription SaaS model therefore **cannot be
deployed on XTTS-v2 as-is**. A commercial launch would need a commercial licence from the rights holder, or a
commercially licensed model swapped in behind `XTTSEngine`.

Data used in experiments: LibriSpeech (CC BY 4.0). Evaluation models: WavLM-SV and Whisper (MIT), UTMOS via
[tarepan/SpeechMOS](https://github.com/tarepan/SpeechMOS) (MIT). UTMOS is fetched with `torch.hub` and runs
third-party code, so it is off in the local quick config.

## Responsible use

See [docs/ETHICS.md](docs/ETHICS.md). In short, the app and CLI require explicit consent, fine-tuning data is limited to the two authors (both consented), every
output is labelled as AI-generated, and uploads are kept only in temporary storage and deleted within an hour. The
app states the acceptable-use rules and a misuse-reporting contact (set `MYVOICE_ABUSE_CONTACT` in `.env`). There are
no user accounts or access control in this prototype.
