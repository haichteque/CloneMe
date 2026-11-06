"""Command-line interface.

Examples::

    python -m myvoice.cli synth --ref my_voice.wav --text "Hello there." --out hello.wav
    python -m myvoice.cli synth --ref my_voice.wav --text-file script.txt --ckpt my-finetune
    python -m myvoice.cli analyze my_voice.wav
    python -m myvoice.cli models
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from myvoice import config


def _cmd_analyze(args) -> int:
    from myvoice.audio import analyze, load_audio

    y = load_audio(args.path)
    print(analyze(y, config.COND_SR).to_markdown())
    return 0


def _cmd_models(_args) -> int:
    from myvoice.engine import PRETRAINED, list_finetuned

    print(PRETRAINED)
    for name, path in list_finetuned().items():
        print(f"{name}\t{path}")
    return 0


def _guard(device: str):
    from myvoice.verify import get_guard

    return get_guard(device)


def _cmd_synth(args) -> int:
    from myvoice.audio import prepare_reference
    from myvoice.disclosure import disclosure_filename, write_disclosed_wav
    from myvoice.engine import XTTSEngine

    if not args.consent:
        print(
            "Refusing to clone: pass --consent to confirm you own this voice or have the speaker's "
            "explicit permission.",
            file=sys.stderr,
        )
        return 2
    text = Path(args.text_file).read_text(encoding="utf-8") if args.text_file else args.text
    if not text:
        print("Provide --text or --text-file", file=sys.stderr)
        return 2

    ref, report = prepare_reference(args.ref, reduce_noise=args.denoise)
    print(report.to_markdown(), "\n")
    engine = XTTSEngine(device=args.device)
    latents = engine.get_latents(ref, source=args.ckpt)
    res = engine.synthesize(
        text,
        latents,
        language=args.lang,
        source=args.ckpt,
        temperature=args.temperature,
        speed=args.speed,
        seed=args.seed,
        guard=_guard(engine.device) if (args.lang == "ur" and not args.no_runon_check) else None,
    )
    out = Path(args.out) if args.out else config.OUTPUTS_DIR / disclosure_filename(text)
    write_disclosed_wav(out, res.wav, res.sample_rate, model=args.ckpt)
    print(
        f"Wrote {out}  ({res.duration_s:.1f} s audio, {res.elapsed_s:.1f} s compute, "
        f"RTF {res.rtf:.2f}, {len(res.chunks)} chunk(s), {res.retries} regenerated)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="myvoice", description="MyVoice AI command line")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="clone a voice and speak text")
    s.add_argument("--ref", required=True, help="reference recording of the voice (3–30 s)")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--text-file")
    s.add_argument("--out", help="output WAV path (default: outputs/<auto>.wav)")
    s.add_argument("--lang", default="en", choices=list(config.LANGUAGES))
    s.add_argument("--ckpt", default="pretrained", help="'pretrained', a fine-tuned name, or a checkpoint dir")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--denoise", action="store_true", help="apply noise reduction to the reference")
    s.add_argument("--device", default=None)
    s.add_argument("--consent", action="store_true", help="confirm you have the right to use this voice")
    s.add_argument("--no-runon-check", action="store_true",
                   help="Urdu: skip the Whisper check that regenerates sentences the model ran on (faster)")
    s.set_defaults(func=_cmd_synth)

    a = sub.add_parser("analyze", help="print a quality report for a recording")
    a.add_argument("path")
    a.set_defaults(func=_cmd_analyze)

    m = sub.add_parser("models", help="list available models")
    m.set_defaults(func=_cmd_models)

    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
