# Ethics and responsible use

Voice cloning can be used to impersonate people, commit fraud (for example "it's me, send money" calls) and
produce non-consensual content. MyVoice AI is designed around **authorised use of your own voice**.

## Safeguards implemented

| Risk | Safeguard | Where |
|---|---|---|
| Cloning someone without permission | A consent checkbox must be ticked before *Generate* is enabled, and the server re-checks it. The CLI refuses to run without `--consent`. | `myvoice/app.py` (`generate`, `toggle_generate`), `myvoice/cli.py` |
| Generated audio passed off as real | Every file is named `myvoice-ai-generated_…wav` and carries RIFF INFO metadata (`title=AI-generated speech`, `comment=…Not a real recording.`). The UI shows an AI-generated banner. | `myvoice/disclosure.py` |
| Retention of biometric voice data | Uploads and outputs live only in temporary storage. Gradio's cache and the output folder are purged after 1 hour (`delete_cache`, `_cleanup_old_outputs`). Speaker latents are held in memory only (bounded LRU) and never written to disk. | `myvoice/app.py`, `myvoice/engine.py` |
| Private recordings leaking | Kaggle datasets created by `kaggle_ops.py` are **private** by default. Recordings under `data/my_voice/` are git-ignored; never commit them. | `scripts/kaggle_ops.py` |
| Fine-tuning on a voice without permission | Fine-tuning and experiment data are limited to the project members' own voices, used with their consent. | `data/my_voice/` |
| Accent fine-tuning on other people's speech | The optional accent fine-tune (`my-voice-pk`) also trains on public Pakistani-accented English: the Speech Accent Archive (CC BY-NC-SA 4.0), UrduSpeech's `EngPk` subset (CC BY 4.0, from YouTube/PTV, so speakers did not consent individually) and optionally Common Voice (CC0). The audio is downloaded to the git-ignored `data/pk_corpus/`, uploaded only to a **private** Kaggle dataset, and never redistributed. IDEA (dialectsarchive.com) forbids copying its sound files, so it is never downloaded or uploaded. These speakers are not offered as reference voices, and the model is for non-commercial research use only. | `scripts/fetch_pk_corpus.py`, `scripts/kaggle_ops.py` |
| Acceptable use / reporting | The UI states that impersonation, fraud and deception are prohibited, asks users to label published audio, and names a misuse-reporting contact (`MYVOICE_ABUSE_CONTACT`). | `myvoice/app.py` |
| Misuse of licensed weights | The model download stops unless the CPML licence is accepted explicitly (`COQUI_TOS_AGREED=1`). The README states that commercial deployment is not permitted on XTTS-v2. | `myvoice/engine.py`, `README.md` |

## Known limits of this prototype

- **Fine-tuned checkpoints are persistent voice models.** They live in `models/finetuned/` and, unlike the speaker
  latents, are written to disk. They are an optional extension to the pretrained-weights core.
  Delete a checkpoint when it is no longer needed. Recordings
  in `data/my_voice/` and the private Kaggle datasets are kept until you delete them.
- **No access control.** There are no accounts or logins, and `--share` creates a public `gradio.live` link.
- **No automated reporting workflow.** The UI only shows a contact address.

## What a public, commercial deployment would also need

- Identity-bound consent: for example, the user reads a randomly generated sentence that must match the uploaded
  voice. This blocks cloning from scraped audio of someone else.
- An inaudible watermark and a detector, in addition to metadata, because metadata is stripped easily.
- A real abuse-reporting workflow, access controls, rate limits, and blocklists for public figures.
- A data-protection review: voice is biometric data under GDPR and similar laws.
- A commercially licensed model (see README).
