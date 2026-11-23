"""MyVoice AI – Gradio web application.

    python -m myvoice.app                 # http://127.0.0.1:7860
    python -m myvoice.app --share         # public *.gradio.live link (used on Kaggle)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr

from myvoice import config
from myvoice.audio import AudioValidationError, analyze, load_audio, preprocess, save_wav
from myvoice.disclosure import disclosure_filename, write_disclosed_wav
from myvoice.engine import PRETRAINED, get_engine, list_finetuned

logger = logging.getLogger("myvoice.app")

OUTPUT_TTL_S = 3600  # generated files and Gradio's cached uploads are deleted after an hour
_OUT_DIR = Path(tempfile.gettempdir()) / "myvoice_outputs"

CONSENT_LABEL = (
    "I confirm that this is my own voice, or that I have the speaker's explicit permission to clone it, "
    "and that I will not use the generated audio to deceive or impersonate anyone."
)

_contact = os.environ.get("MYVOICE_ABUSE_CONTACT", "").strip()
REPORT_MISUSE = (
    f"To report misuse, contact {_contact}." if _contact
    else "To report misuse, contact the project maintainers (set MYVOICE_ABUSE_CONTACT to show an address here)."
)

CSS = """
.disclosure {border-left: 4px solid #eda100; padding: 8px 12px; background: rgba(237,161,0,0.08); border-radius: 6px;}
.step-title h3 {margin-bottom: 0;}
footer {visibility: hidden;}
"""

EXAMPLE_TEXTS = [
    ["Hi everyone, welcome back to the channel! Today I'm going to show you something really exciting."],
    ["Photosynthesis is the process by which green plants use sunlight to turn water and carbon dioxide into food."],
]


# --------------------------------------------------------------------------------------- helpers
def _model_choices() -> list[tuple[str, str]]:
    return [("XTTS-v2 pretrained (zero-shot)", PRETRAINED)] + [
        (f"Fine-tuned: {name}", name) for name in list_finetuned()
    ]


def _cleanup_old_outputs() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - OUTPUT_TTL_S
    for f in _OUT_DIR.glob("*.wav"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


# --------------------------------------------------------------------------------------- callbacks
def file_to_reference(video_path: str | None):
    """Decode an uploaded audio/video file (WAV, MP3, M4A, MP4, WhatsApp audio...) into a WAV sample.

    gr.Audio only accepts audio/* uploads in the browser (rejecting e.g. .mp4), so uploads go through a
    gr.File box and the converted WAV is shown in the (microphone-only) Audio widget.
    """
    if not video_path:
        return gr.update()
    try:
        y = load_audio(video_path, config.COND_SR)
    except AudioValidationError as exc:
        raise gr.Error(str(exc)) from exc
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = _OUT_DIR / f"ref_{Path(video_path).stem}_{int(time.time())}.wav"
    save_wav(out, y, config.COND_SR)
    return str(out)


def analyze_reference(ref_path: str | None, reduce_noise: bool) -> str:
    if not ref_path:
        return "_Upload or record 10–30 seconds of clear speech to see a quality report._"
    try:
        y = load_audio(ref_path)
    except AudioValidationError as exc:
        return f"❌ {exc}"
    rep = analyze(y, config.COND_SR)
    md = rep.to_markdown()
    if reduce_noise and rep.ok:
        cleaned = analyze(preprocess(y, config.COND_SR, reduce_noise=True), config.COND_SR)
        md += f"\n\nWith noise reduction: estimated SNR ≈ **{cleaned.snr_db:.0f} dB**."
    return md


def toggle_generate(consent: bool):
    return gr.update(interactive=bool(consent))


def generate(
    ref_path: str | None,
    text: str,
    reduce_noise: bool,
    consent: bool,
    model: str,
    temperature: float,
    speed: float,
    seed: float | None,
    progress=gr.Progress(),
):
    if not consent:
        raise gr.Error("Please confirm you have the right to use this voice before generating.")
    if not ref_path:
        raise gr.Error("Please upload or record a voice sample first (Step 1).")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please enter the text you want to hear (Step 2).")
    if len(text) > config.MAX_TEXT_CHARS:
        raise gr.Error(f"Text is too long ({len(text)} characters). The limit is {config.MAX_TEXT_CHARS}.")

    engine = get_engine()
    progress(0.02, desc="Loading model (first run can take a minute)…")
    try:
        engine.get_model(model or PRETRAINED)
    except Exception as exc:
        logger.exception("Model load failed")
        raise gr.Error(f"Could not load the model: {exc}") from exc

    progress(0.08, desc="Analysing your voice…")
    try:
        raw = load_audio(ref_path)
        report = analyze(raw, config.COND_SR)
        if not report.ok:
            raise AudioValidationError(" ".join(report.errors))
        ref = preprocess(raw, config.COND_SR, reduce_noise=reduce_noise)
        latents = engine.get_latents(ref, source=model or PRETRAINED)
    except AudioValidationError as exc:
        raise gr.Error(str(exc)) from exc

    seed_val = int(seed) if seed is not None and seed >= 0 else None
    res = engine.synthesize(
        text,
        latents,
        language=config.LANGUAGE,
        source=model or PRETRAINED,
        temperature=float(temperature),
        speed=float(speed),
        seed=seed_val,
        progress=lambda p, desc=None: progress(p, desc=desc),
    )

    _cleanup_old_outputs()
    out_path = write_disclosed_wav(_OUT_DIR / disclosure_filename(text), res.wav, res.sample_rate, model=model)
    stats = (
        f"✅ Generated **{res.duration_s:.1f} s** of audio in **{res.elapsed_s:.1f} s** "
        f"on `{engine.device}` (real-time factor {res.rtf:.2f}) · {len(res.chunks)} segment(s) · "
        f"reference quality: {report.rating}"
    )
    return str(out_path), gr.update(value=str(out_path), visible=True), stats


# --------------------------------------------------------------------------------------- layout
def build_ui() -> gr.Blocks:
    device = config.get_device()
    cpu_note = (
        "\n\n> ⏱️ Running on **CPU**: expect roughly 10–60 seconds per sentence. "
        "Use the Kaggle notebook for GPU speed."
        if device == "cpu"
        else ""
    )
    with gr.Blocks(title="MyVoice AI", delete_cache=(OUTPUT_TTL_S, OUTPUT_TTL_S)) as demo:
        gr.Markdown(
            "# 🎙️ MyVoice AI\n**Your Voice, Your Words.** Upload a short recording of your voice, type any text, and "
            "hear it spoken in your voice. Zero-shot voice cloning with the XTTS-v2 generative speech model." + cpu_note
        )
        gr.Markdown(
            "All audio produced here is **AI-generated**. Only clone voices you own or have explicit permission "
            "to use. Uploaded recordings are processed in temporary storage and deleted automatically after 1 hour.",
            elem_classes="disclosure",
        )
        gr.Markdown(
            "**Acceptable use:** impersonating a person without their permission, fraud and deception are prohibited. "
            "Label published audio as AI-generated. " + REPORT_MISUSE + " "
            "_Prototype: there are no user accounts, so do not share the app link with people you don't trust._"
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("### Step 1 · Your voice", elem_classes="step-title")
                upload_box = gr.File(
                    label="Upload a voice sample (WAV, MP3, M4A, OGG, FLAC, WebM, MP4, MOV, WhatsApp audio…)",
                    file_count="single",
                    file_types=["audio", "video", ".mp4", ".m4a", ".mov", ".m4v", ".mkv", ".webm", ".opus",
                                ".ogg", ".oga", ".mp3", ".wav", ".flac", ".aac", ".amr", ".3gp"],
                )
                ref_audio = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label="Voice sample (10–30 s of clear speech)",
                )
                reduce_noise = gr.Checkbox(label="Reduce background noise", value=False)
                quality = gr.Markdown("_Upload or record 10–30 seconds of clear speech to see a quality report._")

                gr.Markdown("### Step 2 · Your words", elem_classes="step-title")
                text = gr.Textbox(
                    label="Text to speak",
                    lines=5,
                    max_length=config.MAX_TEXT_CHARS,
                    placeholder="Type what you want your voice to say…",
                )
                gr.Examples(EXAMPLE_TEXTS, inputs=[text], label="Example scripts")

                with gr.Accordion("Advanced settings", open=False):
                    with gr.Row():
                        model = gr.Dropdown(_model_choices(), value=PRETRAINED, label="Model", scale=4)
                        refresh = gr.Button("↻", scale=0, min_width=48)
                    temperature = gr.Slider(0.1, 1.0, value=0.7, step=0.05, label="Expressiveness (temperature)")
                    speed = gr.Slider(0.7, 1.3, value=1.0, step=0.05, label="Speaking speed")
                    seed = gr.Number(value=-1, precision=0, label="Seed (−1 = random)")

                consent = gr.Checkbox(label=CONSENT_LABEL, value=False)
                go = gr.Button("Generate speech", variant="primary", interactive=False)

            with gr.Column(scale=1):
                gr.Markdown("### Step 3 · Listen & download", elem_classes="step-title")
                out_audio = gr.Audio(label="Generated speech (AI-generated)", type="filepath", interactive=False,
                                     buttons=["download"])
                out_file = gr.DownloadButton("Download WAV", visible=False)
                stats = gr.Markdown()
                gr.Markdown(
                    "Downloaded files carry an *AI-generated* tag in their name and WAV metadata. "
                    "Tips: record in a quiet room, keep a steady distance from the mic, and speak naturally. "
                    "10–30 seconds of speech gives the best similarity."
                )

        upload_box.upload(file_to_reference, upload_box, ref_audio)
        ref_audio.change(analyze_reference, [ref_audio, reduce_noise], quality)
        reduce_noise.change(analyze_reference, [ref_audio, reduce_noise], quality)
        consent.change(toggle_generate, consent, go)
        refresh.click(lambda: gr.update(choices=_model_choices()), None, model)
        go.click(
            generate,
            [ref_audio, text, reduce_noise, consent, model, temperature, speed, seed],
            [out_audio, out_file, stats],
            concurrency_limit=1,
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MyVoice AI web app")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-preload", action="store_true", help="don't load the model at startup")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if not args.no_preload:
        threading.Thread(target=lambda: get_engine().get_model(PRETRAINED), daemon=True).start()

    demo = build_ui()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(primary_hue="blue"),
        css=CSS,
        allowed_paths=[str(_OUT_DIR)],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
