"""Fine-tune the XTTS-v2 GPT decoder on one speaker and export a self-contained checkpoint.

    python -m myvoice.finetune.train --data data/ft_data --name my-voice --out models/finetuned

Uses the training routine that ships with coqui-tts (``TTS.demos.xtts_ft_demo.utils.gpt_train``), with
lr 5e-6 and AdamW. Afterwards it writes ``<out>/<name>/`` with:

* model.pth – inference weights only (trainer/optimizer state and DVAE removed; fp16 by default)
* config.json, vocab.json – copied from the base XTTS-v2 release
* reference.wav – a training clip to use as the speaker reference
* train_info.json – hyper-parameters, dataset stats and the final losses

``XTTSEngine`` / the app / the CLI load this folder directly (``--ckpt <name>``).
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

logger = logging.getLogger("myvoice.finetune.train")

DROP_PREFIXES = ("torch_mel_spectrogram_style_encoder", "torch_mel_spectrogram_dvae", "dvae")


def _latest_checkpoint(run_dir: Path) -> Path:
    cands = list(run_dir.rglob("best_model*.pth")) or list(run_dir.rglob("checkpoint_*.pth"))
    if not cands:
        raise FileNotFoundError(f"No checkpoint found under {run_dir}")
    return max(cands, key=lambda p: p.stat().st_mtime)


def export_checkpoint(trainer_ckpt: Path, dest: Path, fp16: bool = True) -> Path:
    """Strip a trainer checkpoint down to the XTTS inference state dict."""
    import torch

    ckpt = torch.load(trainer_ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    out = {}
    for k, v in state.items():
        k = k[len("xtts."):] if k.startswith("xtts.") else k
        if k.split(".")[0] in DROP_PREFIXES:
            continue
        if fp16 and torch.is_tensor(v) and v.is_floating_point():
            v = v.half()
        out[k] = v
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": out}, dest)
    return dest


def export_best_so_far(run_dir: Path, dest: Path, fp16: bool = True) -> str | None:
    """Export the newest ``best_model*.pth`` as a small inference checkpoint, then delete the trainer files.

    Trainer checkpoints carry optimizer state (~5 GB), so keeping them fills Kaggle's disk. The fp16 export
    (~1 GB) is enough to continue from later (``--init-ckpt``) or to synthesise with. Returns the source name.
    """
    cands = sorted(Path(run_dir).rglob("best_model*.pth"), key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    export_checkpoint(cands[-1], dest / "model.pth", fp16=fp16)
    for c in cands:
        c.unlink(missing_ok=True)
    return cands[-1].name


def seed_base_checkpoint(init_ckpt: Path, work: Path) -> Path:
    """Place a previous fine-tune where ``train_gpt`` looks for the base XTTS files so it continues from it.

    ``train_gpt`` only downloads the stock model.pth / vocab.json / config.json when they are missing.
    """
    base = work / "run" / "training" / "XTTS_v2.0_original_model_files"
    base.mkdir(parents=True, exist_ok=True)
    for name in ("model.pth", "vocab.json", "config.json"):
        src = Path(init_ckpt) / name
        if not src.is_file():
            raise SystemExit(f"--init-ckpt {init_ckpt} is missing {name}")
        shutil.copyfile(src, base / name)
    return base


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, type=Path, help="output of myvoice.finetune.prepare")
    p.add_argument("--name", default="my-voice")
    p.add_argument("--out", type=Path, default=Path("models/finetuned"))
    p.add_argument("--language", default="en")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-audio-seconds", type=float, default=11.6)
    p.add_argument("--init-ckpt", type=Path, help="continue from this fine-tuned checkpoint folder instead of stock XTTS-v2")
    p.add_argument("--reference", type=Path, help="clip to save as reference.wav (default: longest training sentence)")
    p.add_argument("--fp32", action="store_true", help="export full-precision weights (≈1.8 GB instead of ≈0.9 GB)")
    p.add_argument("--cleanup", action="store_true", help="delete the training run directory afterwards")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from myvoice.compat import patch_coqui_audio_io

    patch_coqui_audio_io()
    from TTS.demos.xtts_ft_demo.utils.gpt_train import train_gpt
    from TTS.demos.xtts_ft_demo.utils import gpt_train

    # The stock recipe keeps a periodic checkpoint next to the best model (~5 GB each with optimizer
    # state), which fills Kaggle's ~20 GB working disk mid-run. Keep only the best model.
    _stock_config = gpt_train.GPTTrainerConfig

    def _lean_config(*args, **kwargs):
        kwargs.update(save_step=10**9, save_checkpoints=False)  # override what train_gpt passes
        return _stock_config(*args, **kwargs)

    gpt_train.GPTTrainerConfig = _lean_config

    dest = a.out / a.name
    dest.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}
    _stock_trainer = gpt_train.Trainer

    class _ExportingTrainer(_stock_trainer):
        """After each epoch's best-model save, export a small model so an interrupted run is still usable."""

        def save_best_model(self) -> None:
            super().save_best_model()
            src = export_best_so_far(Path(self.output_path), dest, fp16=not a.fp32)
            if src is None:
                return
            exported["source"] = src
            for f, target in ((Path(self.output_path) / "config.json", "config.json"),
                              (Path(self.config.model_args.tokenizer_file), "vocab.json")):
                if f.is_file():
                    shutil.copy(f, dest / target)
            if a.reference:
                shutil.copy(a.reference, dest / "reference.wav")
            logger.info("Epoch %s: exported %s to %s", self.epochs_done, src, dest / "model.pth")

    gpt_train.Trainer = _ExportingTrainer

    train_csv, eval_csv = a.data / "metadata_train.csv", a.data / "metadata_eval.csv"
    if not train_csv.is_file():
        raise SystemExit(f"{train_csv} not found; run myvoice.finetune.prepare first")
    work = a.out / f"_run_{a.name}"
    if a.init_ckpt:
        seed_base_checkpoint(a.init_ckpt, work)
    t0 = time.time()
    try:
        config_path, _orig_ckpt, vocab_path, run_dir, speaker_ref = train_gpt(
            a.language, a.epochs, a.batch_size, a.grad_accum, str(train_csv), str(eval_csv), str(work),
            max_audio_length=int(a.max_audio_seconds * 22050),
        )
    except BaseException:
        if a.cleanup:  # a crash still leaves the last per-epoch export in dest; drop the bulky run dir
            shutil.rmtree(work, ignore_errors=True)
        if (dest / "model.pth").is_file():
            logger.error("Training failed, but the last finished epoch is saved in %s (continue with --init-ckpt)", dest)
        raise
    elapsed = time.time() - t0

    best_name = exported.get("source")
    if best_name is None:  # e.g. the epoch hook never fired: fall back to whatever the trainer left behind
        best = _latest_checkpoint(Path(run_dir))
        export_checkpoint(best, dest / "model.pth", fp16=not a.fp32)
        best_name = best.name
    shutil.copy(config_path, dest / "config.json")
    shutil.copy(vocab_path, dest / "vocab.json")
    shutil.copy(a.reference or speaker_ref, dest / "reference.wav")

    losses = {}
    log = next(Path(run_dir).rglob("trainer_0_log.txt"), None)
    if log is not None:
        for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
            for key in ("avg_loss", "avg_loss_text_ce", "avg_loss_mel_ce"):
                if f"| > {key}:" in line:
                    try:
                        losses[key] = float(line.split(":")[1].split()[0])
                    except (IndexError, ValueError):
                        pass
    dataset_info = a.data / "dataset_info.json"
    info = {
        "name": a.name, "base_model": a.init_ckpt.name if a.init_ckpt else "XTTS-v2", "language": a.language, "epochs": a.epochs,
        "batch_size": a.batch_size, "grad_accum": a.grad_accum, "lr": 5e-6, "train_minutes": round(elapsed / 60, 1),
        "source_checkpoint": best_name, "fp16_export": not a.fp32, "final_eval_losses": losses,
        "dataset": json.loads(dataset_info.read_text()) if dataset_info.is_file() else None,
    }
    (dest / "train_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if a.cleanup:
        shutil.rmtree(work, ignore_errors=True)
    logger.info("Exported fine-tuned model to %s (%s)", dest, info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
