![cover](demo/images/cover.png)

# 🎙️ CloneMe - Your Voice, Your Words

> Upload a short sample of your voice, type any text, and hear it spoken in your voice. Zero-shot voice cloning with XTTS-v2, running on your own machine or a Kaggle GPU. No training needed.

[![XTTS-v2](https://img.shields.io/badge/model-XTTS--v2-blueviolet)](https://github.com/idiap/coqui-ai-TTS)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)]()
[![Gradio 6](https://img.shields.io/badge/Gradio-6-F97316)]()
[![Runs locally](https://img.shields.io/badge/synthesis-on%20your%20machine-success)]()
[![Non-commercial](https://img.shields.io/badge/model%20licence-non--commercial-lightgrey)](https://coqui.ai/cpml)

---

## 📥 Install & Run

You need Python 3.10–3.13, [uv](https://docs.astral.sh/uv/) and about 2 GB of disk space for the model.

```powershell
git clone https://github.com/haichteque/CloneMe.git
cd CloneMe
uv venv .venv --python 3.13
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv -r requirements.txt -r requirements-eval.txt
uv pip install --python .venv -e . --no-deps
copy .env.example .env                 # set COQUI_TOS_AGREED=1 (Kaggle credentials are optional)
.venv\Scripts\python -m cloneme.app    # http://127.0.0.1:7860
```

The first run downloads XTTS-v2 (≈1.9 GB). On a laptop CPU expect about 3–4 s of compute per second of audio; a Kaggle T4 is faster than real time.

**Command line**

```powershell
python -m cloneme.cli analyze my_voice.wav                       # quality report
python -m cloneme.cli synth --consent --ref my_voice.wav --text "Hello there!" --out hello.wav
python -m cloneme.cli synth --consent --ref my_voice.wav --text-file script.txt --ckpt my-voice   # fine-tuned
python -m cloneme.cli models
```

---

## 💡 Why CloneMe?

- **Your recording stays with you.** Synthesis runs locally; no voice-cloning API receives your audio.
- **No training step.** 10–30 seconds of speech is enough to try it.
- **Tells you if the sample is good.** Duration, noise, clipping and silence are checked before you generate.
- **Consent and disclosure built in.** Generation is locked until you confirm the voice is yours or permitted, and every file is tagged AI-generated.
- **Measured, not guessed.** An experiment suite shows how recording length and quality affect the clone.

---

## 🎬 Demo

![demo](demo/images/demo.gif)

*Real app on a laptop CPU. The wait during generation is shortened.*

---

## 📊 Comparison

| Capability | Standard text-to-speech | Hosted voice-cloning services | **CloneMe** |
|:---|:---:|:---:|:---:|
| Speaks in your voice | ❌ | ✔ | **✔** |
| Audio processed on your machine | Varies | ❌ | **✔** |
| Reference quality report | ❌ | Varies | **✔** |
| Optional fine-tuning | ❌ | Varies | **✔ (Kaggle GPU)** |
| Commercial use | Varies | Usually on paid plans | ❌ Non-commercial only |

---

## 🖼️ Interface Showcase

| Quality report | Consent before generating |
|:---:|:---:|
| ![Quality report](demo/images/quality-report.png) | ![Consent](demo/images/consent.png) |

<div align="center">
  <img src="demo/images/result.png" width="90%" alt="Generated speech ready to play and download" />
  <p><em>Listen, then download a WAV tagged as AI-generated</em></p>
</div>

---

## 🚀 Features

- **Upload or record** WAV, MP3, M4A, OGG, FLAC, WebM, MP4, MOV or WhatsApp audio.
- **Optional noise reduction** for noisy samples.
- **Up to 1,000 characters** of English text per generation.
- **Expressiveness, speed and seed** controls, plus a model picker for fine-tuned checkpoints.
- **Temporary storage:** uploads and outputs are deleted after an hour.

---

## 🛠️ How It Works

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

---

## 🔬 What Makes a Good Voice Sample?

From 1,050 generations on 6 LibriSpeech speakers ([full results](docs/EXPERIMENTS.md)):

- A quiet room matters more than a long recording.
- Similarity is close to its best from about 6 seconds of clean speech.
- Noise reduction recovers a little of what noise costs, not all of it.

![Speaker similarity vs reference length](docs/figures/secs_vs_duration.png)

---

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| [coqui-tts](https://github.com/idiap/coqui-ai-TTS) · XTTS-v2 | Pretrained voice-cloning model |
| PyTorch | Model execution (CPU locally, CUDA on Kaggle) |
| Gradio 6 | Web interface |
| Librosa · soundfile · noisereduce | Audio loading, checks, preprocessing |
| WavLM-SV · Whisper · UTMOS | Evaluation: similarity, intelligibility, naturalness |

---

## ☁️ Kaggle GPU: Experiments, Fine-Tuning, Hosted App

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

---

## 🎤 Your Own Recordings

```
data/my_voice/
  eval/<name>/*.wav       ≥ 47 s of clean speech per speaker (32 s reference pool + ≥ 15 s held out)
  finetune/*.wav          5–20 minutes of clean speech (any length per file; Whisper segments it)
```

WAV, FLAC, OGG and MP3 load without FFmpeg. m4a/webm need FFmpeg on PATH. See `data/my_voice/README.md`.

---

## 🧪 Development & Testing

```powershell
python -m pytest            # fast tests, no model download
python -m pytest -m slow    # real XTTS clone, checks word error rate and similarity
python -m cloneme.eval.run --config cloneme/eval/configs/quick.yaml   # quick local experiment
```

**Project layout**

```
cloneme/        audio.py · text.py · engine.py · app.py · cli.py · disclosure.py · compat.py · config.py
  eval/         datasets.py · degrade.py · metrics.py · run.py · report.py · configs/{default,quick}.yaml
  finetune/     prepare.py (Whisper segmentation) · train.py (GPT fine-tune + compact export)
kaggle/         notebooks.py (templates) + rendered app/eval/finetune notebooks
scripts/        kaggle_ops.py
tests/          unit tests + slow integration test
docs/           EXPERIMENTS.md · ETHICS.md
```

---

## 🛡️ Responsible Use

Clone only your own voice, or one you have explicit permission to use. Do not impersonate or deceive anyone, and label published audio as AI-generated. There are no user accounts, so do not share an app link with people you do not trust. Details: [docs/ETHICS.md](docs/ETHICS.md).

---

## 👥 Credits

- [XTTS-v2](https://coqui.ai/cpml) by Coqui, through the maintained [coqui-tts](https://github.com/idiap/coqui-ai-TTS) fork.
- Experiment data: LibriSpeech (CC BY 4.0). Evaluation: WavLM-SV and Whisper (MIT), UTMOS via [SpeechMOS](https://github.com/tarepan/SpeechMOS) (MIT). UTMOS runs third-party code fetched with `torch.hub`, so it is off in the quick config.

---

## 📄 Licence

**The XTTS-v2 weights are under the [Coqui Public Model License](https://coqui.ai/cpml): non-commercial use only.** Setting `COQUI_TOS_AGREED=1` accepts it. CloneMe cannot be sold or run as a paid service on XTTS-v2 without a commercial licence or a different model. The code in this repository is released under the [MIT License](LICENSE), which does not cover the model weights or the datasets.
