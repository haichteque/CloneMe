"""MyVoice AI – Gradio web application.

    python -m myvoice.app                 # http://127.0.0.1:7860
    python -m myvoice.app --share         # public *.gradio.live link (used on Kaggle)
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr

from myvoice import config
from myvoice.audio import AudioValidationError, analyze, load_audio, preprocess
from myvoice.disclosure import disclosure_filename, write_disclosed_wav
from myvoice.engine import PRETRAINED, get_engine, list_finetuned
from myvoice.urdu import has_urdu
from myvoice.verify import get_guard

logger = logging.getLogger("myvoice.app")

OUTPUT_TTL_S = 3600  # generated files and Gradio's cached uploads are deleted after an hour
_OUT_DIR = Path(tempfile.gettempdir()) / "myvoice_outputs"

CONSENT_LABEL = (
    "I confirm that this is my own voice, or that I have the speaker's explicit permission to clone it, "
    "and that I will not use the generated audio to deceive or impersonate anyone."
)

CSS = """
.disclosure {border-left: 4px solid #eda100; padding: 8px 12px; background: rgba(237,161,0,0.08); border-radius: 6px;}
.step-title h3 {margin-bottom: 0;}
footer {visibility: hidden;}
"""

EXAMPLE_TEXTS = [
    ["Hi everyone, welcome back to the channel! Today I'm going to show you something really exciting.", "en"],
    ["Photosynthesis is the process by which green plants use sunlight to turn water and carbon dioxide into food.", "en"],
    ["السلام علیکم دوستو! ہمارے چینل پر خوش آمدید، آج ہم ایک نئی چیز سیکھیں گے۔", "ur"],
    ["آج کا سبق بہت آسان ہے۔ اگر آپ کو کوئی سوال ہو تو ضرور پوچھیں۔", "ur"],
]

URDU_TIP = (
    "🗣️ **Urdu** is spoken by the Hindi model after converting your text to Hindi script, because spoken Urdu and "
    "Hindi are the same language. If a word or name is pronounced wrongly, add zer/zabar/pesh to it, e.g. "
    "**حُذَیفہ** instead of حذیفہ."
)


# --------------------------------------------------------------------------------------- helpers
def _language_choices() -> list[tuple[str, str]]:
    return [
        (name if code in config.SUPPORTED_LANGUAGES else f"{name} (experimental)", code)
        for code, name in config.LANGUAGES.items()
    ]


def on_language_change(language: str):
    urdu = language == "ur"
    return (
        gr.update(rtl=urdu, placeholder="یہاں اردو میں لکھیں…" if urdu else "Type what you want your voice to say…"),
        gr.update(visible=urdu),
    )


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
    language: str,
    reduce_noise: bool,
    consent: bool,
    model: str,
    temperature: float,
    speed: float,
    seed: float | None,
    runon_check: bool = True,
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
    if language == "ur" and not has_urdu(text):
        raise gr.Error("Urdu is selected but the text has no Urdu script. Type in Urdu (اردو), or choose English.")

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
        language=language or "en",
        source=model or PRETRAINED,
        temperature=float(temperature),
        speed=float(speed),
        seed=seed_val,
        progress=lambda p, desc=None: progress(p, desc=desc),
        guard=get_guard(engine.device) if (language == "ur" and runon_check) else None,
    )

    _cleanup_old_outputs()
    out_path = write_disclosed_wav(_OUT_DIR / disclosure_filename(text), res.wav, res.sample_rate, model=model)
    stats = (
        f"✅ Generated **{res.duration_s:.1f} s** of audio in **{res.elapsed_s:.1f} s** "
        f"on `{engine.device}` (real-time factor {res.rtf:.2f}) · {len(res.chunks)} segment(s) · "
        f"reference quality: {report.rating}"
    )
    if res.retries:
        stats += f" · regenerated {res.retries} sentence attempt(s) that ran on"
    if res.model_text and res.model_text != text:
        model_name = config.LANGUAGES.get(res.model_language, res.model_language)
        stats += (
            f"\n\n<details><summary>Read by the {model_name} model as</summary>\n\n"
            f"{res.model_text}\n\n</details>"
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
            "to use. Uploaded recordings are processed in temporary storage and deleted automatically.",
            elem_classes="disclosure",
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                gr.Markdown("### Step 1 · Your voice", elem_classes="step-title")
                ref_audio = gr.Audio(
                    sources=["upload", "microphone"],
                    type="filepath",
                    label="Voice sample (10–30 s of clear speech)",
                )
                reduce_noise = gr.Checkbox(label="Reduce background noise", value=False)
                quality = gr.Markdown("_Upload or record 10–30 seconds of clear speech to see a quality report._")

                gr.Markdown("### Step 2 · Your words", elem_classes="step-title")
                language = gr.Dropdown(_language_choices(), value="en", label="Language")
                with gr.Group(visible=False) as urdu_box:
                    gr.Markdown(URDU_TIP)
                    runon_check = gr.Checkbox(
                        value=True,
                        label="Check for run-on speech and regenerate if needed (more reliable; adds ~10 s per "
                        "sentence on CPU)",
                    )
                text = gr.Textbox(
                    label="Text to speak",
                    lines=5,
                    max_length=config.MAX_TEXT_CHARS,
                    placeholder="Type what you want your voice to say…",
                )
                gr.Examples(EXAMPLE_TEXTS, inputs=[text, language], label="Example scripts")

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

        ref_audio.change(analyze_reference, [ref_audio, reduce_noise], quality)
        reduce_noise.change(analyze_reference, [ref_audio, reduce_noise], quality)
        consent.change(toggle_generate, consent, go)
        language.change(on_language_change, language, [text, urdu_box])
        refresh.click(lambda: gr.update(choices=_model_choices()), None, model)
        go.click(
            generate,
            [ref_audio, text, language, reduce_noise, consent, model, temperature, speed, seed, runon_check],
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
