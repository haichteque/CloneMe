"""Experiment runner: how do reference duration and recording quality affect voice cloning?

    python -m myvoice.eval.run --config myvoice/eval/configs/quick.yaml
    python -m myvoice.eval.run --config myvoice/eval/configs/default.yaml --out outputs/eval/full

The grid is speakers × models × reference durations × recording conditions × sentences. Every row
is appended to ``results.csv`` as soon as it is computed, and a restarted run skips rows that are
already there, so long Kaggle runs can be resumed.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

from myvoice import config
from myvoice.audio import analyze, preprocess, save_wav
from myvoice.eval.datasets import Speaker, librispeech_speakers, own_speakers
from myvoice.eval.degrade import Condition, apply_condition, crop

logger = logging.getLogger("myvoice.eval")

FIELDS = [
    "key", "speaker", "source", "gender", "model", "condition", "noise", "snr_target_db", "telephone",
    "denoise", "duration_s", "ref_seconds_used", "ref_snr_est_db", "sentence_idx", "seed", "text",
    "secs", "wer", "cer", "utmos", "transcript", "gen_s", "audio_s", "rtf", "audio_path",
]
BASELINE_FIELDS = ["speaker", "source", "gender", "secs_real_vs_real", "utmos_real", "heldout_s"]


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def row_key(speaker: str, model: str, cond: str, dur: float, idx: int) -> str:
    return f"{speaker}|{model}|{cond}|{dur:g}|{idx}"


def _read_done(csv_path: Path) -> set[str]:
    if not csv_path.is_file():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r["key"] for r in csv.DictReader(f)}


class _Appender:
    def __init__(self, path: Path, fields: list[str]):
        self.path, self.fields = path, fields
        new = not path.is_file()
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def write(self, row: dict) -> None:
        self.w.writerow(row)
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def collect_speakers(cfg: dict) -> list[Speaker]:
    sp_cfg = cfg.get("speakers", {})
    speakers: list[Speaker] = []
    ls = sp_cfg.get("librispeech", {})
    if ls.get("enabled", True):
        speakers += librispeech_speakers(
            n_female=ls.get("n_female", 3),
            n_male=ls.get("n_male", 3),
            speaker_ids=ls.get("speaker_ids"),
            root=Path(ls["root"]) if ls.get("root") else None,
        )
    own = sp_cfg.get("own", {})
    if own.get("enabled", True):
        own_dir = own.get("dir") or os.environ.get("MYVOICE_OWN_EVAL_DIR")
        speakers += own_speakers(Path(own_dir) if own_dir else None)
    return speakers


def run(cfg: dict, out_dir: Path, device: str | None = None, limit: int | None = None) -> Path:
    from myvoice.engine import PRETRAINED, XTTSEngine
    from myvoice.eval.metrics import MetricSuite

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    results_csv = out_dir / "results.csv"
    baseline_csv = out_dir / "baseline.csv"
    done = _read_done(results_csv)

    sr = config.COND_SR
    lang = cfg.get("language", "en")
    base_seed = int(cfg.get("seed", 1234))
    durations = [float(d) for d in cfg["durations_s"]]
    conditions = [Condition.from_dict(c) for c in cfg["conditions"]]
    cond_by_name = {c.name: c for c in conditions}
    sentences: list[str] = cfg["sentences"]
    syn = cfg.get("synthesis", {})
    finetuned: dict = cfg.get("finetuned") or {}
    ft_conds = cfg.get("conditions_finetuned") or ["clean"]
    save_audio = bool(cfg.get("save_audio", True))

    speakers = collect_speakers(cfg)
    if not speakers:
        raise SystemExit("No speakers found (check LibriSpeech download / data/my_voice/eval).")
    logger.info("Speakers: %s", ", ".join(f"{s.label}({s.gender})" for s in speakers))

    engine = XTTSEngine(device=device)
    metrics = MetricSuite(
        device=engine.device,
        asr_model=cfg.get("metrics", {}).get("asr_model", "openai/whisper-base.en"),
        use_mos=cfg.get("metrics", {}).get("utmos", True),
    )

    # ---- held-out ground truth: real-vs-real similarity is the practical upper bound for SECS
    ref_embs: dict[str, np.ndarray] = {}
    base_rows = []
    for s in speakers:
        half = s.heldout.size // 2
        ref_embs[s.label] = metrics.sv.embed(s.heldout[half:], sr)
        gt = metrics.sv.cosine(metrics.sv.embed(s.heldout[:half], sr), ref_embs[s.label])
        mos = metrics.mos.score(s.heldout, sr) if metrics.mos else math.nan
        base_rows.append({
            "speaker": s.label, "source": s.source, "gender": s.gender,
            "secs_real_vs_real": gt, "utmos_real": mos, "heldout_s": s.heldout.size / sr,
        })
    with open(baseline_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BASELINE_FIELDS)
        w.writeheader()
        w.writerows(base_rows)

    # ---- build the job list
    jobs = []
    for s in speakers:
        models = [(PRETRAINED, conditions)]
        if s.id in finetuned:
            models.append((str(finetuned[s.id]), [cond_by_name[n] for n in ft_conds if n in cond_by_name]))
        for model, conds in models:
            for cond in conds:
                if cond.noise == "babble" and len(speakers) < 2:
                    logger.warning("Skipping %s for %s: babble needs other speakers", cond.name, s.label)
                    continue
                for dur in durations:
                    if dur * sr > s.reference_pool.size:
                        continue
                    for idx in range(len(sentences)):
                        k = row_key(s.label, model, cond.name, dur, idx)
                        if k not in done:
                            jobs.append((s, model, cond, dur, idx, k))
    if limit:
        jobs = jobs[:limit]
    logger.info("%d generations to run (%d already done)", len(jobs), len(done))

    appender = _Appender(results_csv, FIELDS)
    ref_cache: dict[tuple, tuple] = {}
    t_start = time.perf_counter()
    try:
        for n, (s, model, cond, dur, idx, key) in enumerate(jobs, 1):
            ck = (s.label, model, cond.name, dur)
            if ck not in ref_cache:
                ref_cache.clear()
                # Deterministic noise per (speaker, condition, duration): identical across models.
                rng = np.random.default_rng(zlib.crc32(f"{base_seed}|{s.label}|{cond.name}|{dur:g}".encode()))
                others = [o.reference_pool for o in speakers if o.label != s.label]
                degraded = apply_condition(crop(s.reference_pool, sr, dur), sr, cond, rng, others)
                ref_snr = analyze(degraded, sr).snr_db
                ref = preprocess(degraded, sr, reduce_noise=cond.denoise)
                if save_audio:
                    save_wav(out_dir / "refs" / _slug(s.label) / f"{cond.name}_{dur:g}s.wav", ref, sr)
                lat = engine.get_latents(ref, source=model)
                ref_cache[ck] = (lat, ref_snr, ref.size / sr)
            lat, ref_snr, ref_used = ref_cache[ck]

            seed = base_seed + idx
            text = sentences[idx]
            res = engine.synthesize(
                text, lat, language=lang, source=model, seed=seed,
                temperature=syn.get("temperature", 0.7), speed=syn.get("speed", 1.0),
            )
            m = metrics.evaluate(res.wav, res.sample_rate, text, ref_embs[s.label], lang)
            audio_path = ""
            if save_audio:
                p = out_dir / "audio" / _slug(s.label) / f"{_slug(model)}__{cond.name}__{dur:g}s__{idx}.wav"
                save_wav(p, res.wav, res.sample_rate)
                audio_path = str(p.relative_to(out_dir)).replace("\\", "/")
            appender.write({
                "key": key, "speaker": s.label, "source": s.source, "gender": s.gender, "model": model,
                "condition": cond.name, "noise": cond.noise or "", "snr_target_db": cond.snr_db if cond.snr_db is not None else "",
                "telephone": int(cond.telephone), "denoise": int(cond.denoise), "duration_s": dur,
                "ref_seconds_used": round(ref_used, 2), "ref_snr_est_db": round(ref_snr, 1),
                "sentence_idx": idx, "seed": seed, "text": text,
                "secs": round(m["secs"], 4), "wer": round(m["wer"], 4), "cer": round(m["cer"], 4),
                "utmos": round(m["utmos"], 3) if not math.isnan(m["utmos"]) else "",
                "transcript": m["transcript"], "gen_s": round(res.elapsed_s, 2),
                "audio_s": round(res.duration_s, 2), "rtf": round(res.rtf, 3), "audio_path": audio_path,
            })
            elapsed = time.perf_counter() - t_start
            eta = elapsed / n * (len(jobs) - n)
            logger.info(
                "[%d/%d] %s %s %s %gs #%d  SECS=%.3f WER=%.2f MOS=%s  (eta %.0f min)",
                n, len(jobs), s.label, model, cond.name, dur, idx, m["secs"], m["wer"],
                f"{m['utmos']:.2f}" if not math.isnan(m["utmos"]) else "n/a", eta / 60,
            )
    finally:
        appender.close()
    return results_csv


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in s)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(Path(__file__).parent / "configs" / "quick.yaml"))
    p.add_argument("--out", default=None, help="output dir (default: outputs/eval/<run_name>)")
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None, help="only run the first N pending generations")
    p.add_argument("--no-report", action="store_true")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    for noisy in ("httpx", "urllib3", "filelock", "huggingface_hub", "TTS", "trainer", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config)
    out_dir = Path(args.out) if args.out else config.OUTPUTS_DIR / "eval" / cfg.get("run_name", "run")
    run(cfg, out_dir, device=args.device, limit=args.limit)
    if not args.no_report:
        from myvoice.eval.report import build_report

        build_report(out_dir, listening_per_speaker=int(cfg.get("listening_test_per_speaker", 6)))
    print(f"Done. Results in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
