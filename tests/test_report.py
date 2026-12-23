"""Report generation on synthetic results covering the full default grid."""

import csv
from pathlib import Path

import numpy as np
import yaml

from cloneme.eval.report import build_report
from cloneme.eval.run import BASELINE_FIELDS, FIELDS, row_key

CONFIG = Path(__file__).resolve().parent.parent / "cloneme" / "eval" / "configs" / "default.yaml"


def fake_results(out: Path, with_finetuned: bool = True) -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    rows = []
    speakers = [("librispeech:1089", "librispeech", "M"), ("librispeech:1221", "librispeech", "F"), ("own:me", "own", "?")]
    for spk, src, g in speakers:
        models = ["pretrained"] + (["my-voice"] if with_finetuned and src == "own" else [])
        for model in models:
            for c in cfg["conditions"]:
                if model != "pretrained" and c["name"] not in cfg["conditions_finetuned"]:
                    continue
                for d in cfg["durations_s"]:
                    for i, text in enumerate(cfg["sentences"]):
                        penalty = (30 - (c.get("snr_db") or 30)) * 0.004 + (0.03 if c.get("telephone") else 0)
                        secs = 0.8 + 0.12 * np.log10(d) / np.log10(30) - penalty + rng.normal(0, 0.01)
                        rows.append({
                            "key": row_key(spk, model, c["name"], d, i), "speaker": spk, "source": src, "gender": g,
                            "model": model, "condition": c["name"], "noise": c.get("noise") or "",
                            "snr_target_db": c.get("snr_db", ""), "telephone": int(c.get("telephone", False)),
                            "denoise": int(c.get("denoise", False)), "duration_s": d, "ref_seconds_used": d,
                            "ref_snr_est_db": 40 - penalty * 100, "sentence_idx": i, "seed": i, "text": text,
                            "secs": secs + (0.03 if model != "pretrained" else 0), "wer": max(0, rng.normal(0.05, 0.03)),
                            "cer": 0.02, "utmos": 3.5 - penalty * 5, "transcript": text, "gen_s": 2.0, "audio_s": 4.0,
                            "rtf": 0.5, "audio_path": f"audio/{spk}/{c['name']}_{d}_{i}.wav",
                        })
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "baseline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BASELINE_FIELDS)
        w.writeheader()
        for spk, src, g in speakers:
            w.writerow({"speaker": spk, "source": src, "gender": g, "secs_real_vs_real": 0.97, "utmos_real": 4.0,
                        "heldout_s": 15})


def test_build_report_full_grid(tmp_path):
    fake_results(tmp_path)
    report = build_report(tmp_path, listening_per_speaker=4)
    md = report.read_text(encoding="utf-8")
    for f in ("secs_vs_duration.png", "condition_summary.png", "listening_test.csv", "listening_test_key.csv",
              "summary_condition_duration.csv"):
        assert (tmp_path / f).is_file(), f
    assert "Zero-shot vs. fine-tuned" in md and "Public dataset vs. own recordings" in md
    assert "Noise reduction on `white_10dB`" in md
    assert "white_20dB" in md and "telephone" in md
    with open(tmp_path / "listening_test.csv", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 12  # 4 per speaker × 3 speakers
