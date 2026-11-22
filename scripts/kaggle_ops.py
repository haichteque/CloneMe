"""Kaggle automation for MyVoice AI.

Credentials come from .env: KAGGLE_USERNAME + KAGGLE_KEY (legacy key) or KAGGLE_API_TOKEN (new token);
KAGGLE_USERNAME is always needed to build dataset/kernel ids.

    python scripts/kaggle_ops.py check                       # verify credentials
    python scripts/kaggle_ops.py upload-src                  # code -> private dataset <user>/myvoice-src
    python scripts/kaggle_ops.py upload-voice                # data/my_voice -> private dataset <user>/myvoice-recordings
    python scripts/kaggle_ops.py push eval --config quick --wait      # run experiments on a GPU, fetch results
    python scripts/kaggle_ops.py push finetune --name my-voice --epochs 10 --wait
    python scripts/kaggle_ops.py upload-corpus               # data/pk_corpus -> private dataset <user>/myvoice-pk
    python scripts/kaggle_ops.py upload-models --name my-voice   # models/finetuned/<name> -> <user>/myvoice-models
    python scripts/kaggle_ops.py push finetune --name my-voice-pk --base my-voice --corpus --repeat-own 4 --wait
    python scripts/kaggle_ops.py push app                    # saves the app notebook (open it on kaggle.com, Run All)
    python scripts/kaggle_ops.py status eval
    python scripts/kaggle_ops.py fetch finetune              # checkpoint -> models/finetuned/<name>/
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

# Accept KAGGLE_API_KEY as an alias: new-style tokens (KGAT_…) go to KAGGLE_API_TOKEN, legacy keys to KAGGLE_KEY.
_alias = os.environ.get("KAGGLE_API_KEY", "").strip()
if _alias:
    target = "KAGGLE_API_TOKEN" if _alias.startswith("KGAT_") else "KAGGLE_KEY"
    os.environ.setdefault(target, _alias)

import importlib.util  # noqa: E402

# Load ROOT/kaggle/notebooks.py by path: `import kaggle` would resolve to the Kaggle CLI package.
_spec = importlib.util.spec_from_file_location("myvoice_kaggle_notebooks", ROOT / "kaggle" / "notebooks.py")
notebooks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(notebooks)

BUILD = ROOT / "build" / "kaggle"
OUT = ROOT / "outputs" / "kaggle"
SRC_SLUG = "myvoice-src"
VOICE_SLUG = "myvoice-recordings"
CORPUS_SLUG = "myvoice-pk"
MODELS_SLUG = "myvoice-models"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".opus"}
# Kaggle derives the kernel slug from the title, so these must stay in sync with TITLES.
KERNELS = {"app": "myvoice-ai-app", "eval": "myvoice-ai-eval", "finetune": "myvoice-ai-finetune"}
TITLES = {"app": "MyVoice AI App", "eval": "MyVoice AI Eval", "finetune": "MyVoice AI Finetune"}
TERMINAL = {"complete", "error", "cancelacknowledged", "cancelrequested"}


# ------------------------------------------------------------------------------------------- utils
def kaggle_bin() -> list[str]:
    exe = shutil.which("kaggle", path=str(Path(sys.executable).parent)) or shutil.which("kaggle")
    if not exe:
        sys.exit("kaggle CLI not found: pip install kaggle")
    return [exe]


def kg(*args: str, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = kaggle_bin() + list(args)
    print("$ kaggle", " ".join(args), flush=True)
    res = subprocess.run(cmd, text=True, capture_output=capture, env=os.environ.copy())
    if capture and res.stdout:
        print(res.stdout.strip())
    if check and res.returncode != 0:
        if capture and res.stderr:
            print(res.stderr.strip(), file=sys.stderr)
        sys.exit(f"kaggle {' '.join(args)} failed ({res.returncode})")
    return res


def username() -> str:
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if not user:
        res = subprocess.run(kaggle_bin() + ["config", "view"], text=True, capture_output=True)
        m = re.search(r"username:\s*(\S+)", res.stdout or "")
        if m and m.group(1) != "None":
            user = m.group(1)
    if not user:
        sys.exit("Set KAGGLE_USERNAME in .env (plus KAGGLE_KEY or KAGGLE_API_TOKEN).")
    return user


def require_credentials() -> None:
    has_key = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    has_token = os.environ.get("KAGGLE_API_TOKEN")
    cfg = Path.home() / ".kaggle"
    if not (has_key or has_token or (cfg / "kaggle.json").is_file() or (cfg / "access_token").is_file()):
        sys.exit("No Kaggle credentials. Copy .env.example to .env and fill KAGGLE_USERNAME/KAGGLE_KEY "
                 "or KAGGLE_API_TOKEN.")


def dataset_exists(ref: str) -> bool:
    res = subprocess.run(kaggle_bin() + ["datasets", "status", ref], text=True, capture_output=True)
    return res.returncode == 0 and "ready" in (res.stdout or "").lower()


def _copytree(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))


def publish_dataset(slug: str, title: str, folder: Path, message: str) -> str:
    ref = f"{username()}/{slug}"
    (folder / "dataset-metadata.json").write_text(
        json.dumps({"title": title, "id": ref, "licenses": [{"name": "unknown"}]}, indent=2), encoding="utf-8"
    )
    if dataset_exists(ref):
        kg("datasets", "version", "-p", str(folder), "-m", message, "-r", "zip", "-d")
    else:
        kg("datasets", "create", "-p", str(folder), "-r", "zip")  # private by default
    print(f"Dataset {ref} uploaded (processing may take a minute on Kaggle).")
    return ref


# ------------------------------------------------------------------------------------------- commands
def cmd_check(_a) -> None:
    require_credentials()
    user = username()
    kg("datasets", "list", "--mine", "--max-size", "1", capture=True, check=True)
    print(f"✓ Kaggle credentials work for user '{user}'.")
    for slug in (SRC_SLUG, VOICE_SLUG, CORPUS_SLUG, MODELS_SLUG):
        print(f"  {user}/{slug}: {'exists' if dataset_exists(f'{user}/{slug}') else 'not uploaded yet'}")


def cmd_upload_src(_a) -> None:
    require_credentials()
    stage = BUILD / "src"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    _copytree(ROOT / "myvoice", stage / "myvoice")
    for f in ("requirements.txt", "requirements-eval.txt", "requirements-finetune.txt", "pyproject.toml"):
        shutil.copy(ROOT / f, stage / f)
    publish_dataset(SRC_SLUG, "MyVoice AI source", stage, f"source update {time.strftime('%Y-%m-%d %H:%M')}")


def cmd_upload_voice(a) -> None:
    require_credentials()
    src = Path(a.dir)
    audio = [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in
             {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm", ".opus"}]
    if not audio:
        sys.exit(f"No recordings found in {src}. Put files in {src}/eval/<name>/ and/or {src}/finetune/.")
    print(f"Uploading {len(audio)} recordings from {src} to a PRIVATE Kaggle dataset.")
    stage = BUILD / "recordings"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for sub in ("eval", "finetune"):
        if (src / sub).is_dir():
            _copytree(src / sub, stage / sub)
    publish_dataset(VOICE_SLUG, "MyVoice AI recordings", stage, f"recordings {time.strftime('%Y-%m-%d %H:%M')}")


def cmd_upload_corpus(a) -> None:
    require_credentials()
    src = Path(a.dir)
    # idea_local_only/ holds IDEA clips whose terms forbid redistribution: never upload them.
    audio = [p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
             and "idea_local_only" not in p.parts]
    if not audio:
        sys.exit(f"No audio under {src}. Run scripts/fetch_pk_corpus.py first.")
    print(f"Uploading {len(audio)} clips from {src} to a PRIVATE Kaggle dataset.")
    stage = BUILD / "corpus"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    for sub in sorted(p for p in src.iterdir() if p.is_dir() and p.name != "idea_local_only"):
        _copytree(sub, stage / sub.name)
    for f in ("manifest.csv",):
        if (src / f).is_file():
            shutil.copy(src / f, stage / f)
    publish_dataset(CORPUS_SLUG, "MyVoice AI accent corpus", stage, f"corpus {time.strftime('%Y-%m-%d %H:%M')}")


def cmd_upload_models(a) -> None:
    require_credentials()
    src = ROOT / "models" / "finetuned" / a.name
    if not (src / "model.pth").is_file():
        sys.exit(f"{src}/model.pth not found - fetch or train that model first.")
    stage = BUILD / "models"
    shutil.rmtree(stage, ignore_errors=True)
    _copytree(src, stage / a.name)
    publish_dataset(MODELS_SLUG, "MyVoice AI fine-tuned models", stage, f"model {a.name} {time.strftime('%Y-%m-%d %H:%M')}")


def _kernel_ref(kind: str) -> str:
    return f"{username()}/{KERNELS[kind]}"


def cmd_push(a) -> None:
    require_credentials()
    user = username()
    kind = a.kind
    src_ref = f"{user}/{SRC_SLUG}"
    if not dataset_exists(src_ref):
        sys.exit(f"{src_ref} not found - run `upload-src` first.")
    folder = BUILD / "kernels" / kind
    shutil.rmtree(folder, ignore_errors=True)
    params = {
        "tos": os.environ.get("COQUI_TOS_AGREED", "0"),
        "config": a.config,
        "ft_name": a.name,
        "ft_speaker": a.speaker,
        "epochs": a.epochs,
        "batch": a.batch_size,
        "grad_accum": a.grad_accum,
        "utmos": bool(a.utmos),
        "base": a.base,
        "corpus": bool(a.corpus),
        "repeat_own": a.repeat_own,
        "max_repeat_text": a.max_repeat_text,
    }
    if params["tos"] != "1":
        print("WARNING: COQUI_TOS_AGREED != 1 in .env; the notebook will not be able to download XTTS-v2.")
    notebooks.write(kind, folder, **params)
    datasets = [src_ref]
    voice_ref = f"{user}/{VOICE_SLUG}"
    if dataset_exists(voice_ref):
        datasets.append(voice_ref)
    elif kind == "finetune":
        sys.exit(f"{voice_ref} not found - run `upload-voice` with recordings in data/my_voice/finetune first.")
    if kind == "finetune":
        for flag, slug, hint in ((a.corpus, CORPUS_SLUG, "upload-corpus"), (a.base, MODELS_SLUG, "upload-models")):
            ref = f"{user}/{slug}"
            if flag and not dataset_exists(ref):
                sys.exit(f"{ref} not found - run `{hint}` first.")
            if flag:
                datasets.append(ref)
    kernel_sources = []
    if kind in ("eval", "app") and a.with_finetuned:
        kernel_sources.append(_kernel_ref("finetune"))
    meta = {
        "id": _kernel_ref(kind),
        "title": TITLES[kind],
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": a.accelerator,
        "dataset_sources": datasets,
        "kernel_sources": kernel_sources,
        "competition_sources": [],
        "model_sources": [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    args = ["kernels", "push", "-p", str(folder)]
    if kind == "app" or a.no_run:
        args.append("--no-run")
    kg(*args)
    print(f"Kernel: https://www.kaggle.com/code/{meta['id']}")
    if kind == "app":
        print("Open the link above → Edit → Run All. The gradio.live URL is printed in the last cell.")
        return
    if a.wait:
        wait_for(kind, a.poll)
        cmd_fetch(a)


def kernel_status(kind: str) -> str:
    res = kg("kernels", "status", _kernel_ref(kind), capture=True, check=False)
    text = (res.stdout or "") + (res.stderr or "")
    m = re.search(r'status "?([A-Za-z_.]+)"?', text)
    if not m:
        return f"unknown ({text.strip()[:300] or 'no output; kernel may not exist yet'})"
    status = m.group(1)
    return status.split(".")[-1].lower()


def wait_for(kind: str, poll: int) -> str:
    print(f"Waiting for {kind} kernel to finish (polling every {poll}s)…")
    while True:
        st = kernel_status(kind)
        if st in TERMINAL:
            print(f"Kernel finished with status: {st}")
            if st != "complete":
                print("Check the log: kaggle kernels output", _kernel_ref(kind))
            return st
        time.sleep(poll)


def cmd_status(a) -> None:
    require_credentials()
    print(kernel_status(a.kind))


def cmd_fetch(a) -> None:
    require_credentials()
    kind = a.kind
    dest = OUT / kind
    dest.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", _kernel_ref(kind), "-p", str(dest)]
    if kind == "eval" and not getattr(a, "with_audio", False):
        # A full eval run holds 1,000+ WAVs; streaming them all tends to drop the connection.
        args += ["--file-pattern", r"\.(csv|md|png|yaml|json|log)$"]
    for attempt in range(3):  # files already downloaded are skipped on retry
        if kg(*args, check=False).returncode == 0:
            break
        print(f"Download interrupted (attempt {attempt + 1}/3), retrying…")
    else:
        sys.exit("kaggle kernels output kept failing; re-run `fetch` to resume.")
    if kind == "finetune":
        for ft_dir in dest.rglob("finetuned"):
            for ckpt in ft_dir.iterdir():
                if ckpt.is_dir() and (ckpt / "model.pth").is_file():
                    target = ROOT / "models" / "finetuned" / ckpt.name
                    if target.exists():
                        shutil.rmtree(target)
                    shutil.move(str(ckpt), target)
                    print(f"✓ Fine-tuned model installed: {target}  (select it in the app's Advanced settings)")
    if kind == "eval":
        reports = list(dest.rglob("report.md"))
        for r in reports:
            print(f"✓ Report: {r}")
    print(f"Outputs in {dest}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("upload-src").set_defaults(func=cmd_upload_src)
    uv = sub.add_parser("upload-voice")
    uv.add_argument("--dir", default=str(ROOT / "data" / "my_voice"))
    uv.set_defaults(func=cmd_upload_voice)

    uc = sub.add_parser("upload-corpus")
    uc.add_argument("--dir", default=str(ROOT / "data" / "pk_corpus"))
    uc.set_defaults(func=cmd_upload_corpus)
    um = sub.add_parser("upload-models")
    um.add_argument("--name", default="my-voice")
    um.set_defaults(func=cmd_upload_models)

    ps = sub.add_parser("push")
    ps.add_argument("kind", choices=list(KERNELS))
    ps.add_argument("--config", default="default", help="eval config name (default|quick)")
    ps.add_argument("--name", default="my-voice", help="fine-tuned model name")
    ps.add_argument("--speaker", default="me", help="own-speaker id the fine-tune belongs to (eval comparison)")
    ps.add_argument("--epochs", type=int, default=10)
    ps.add_argument("--batch-size", type=int, default=4)
    ps.add_argument("--grad-accum", type=int, default=1)
    ps.add_argument("--base", default="", help="finetune: continue from this model in the myvoice-models dataset")
    ps.add_argument("--corpus", action="store_true", help="finetune: also train on the myvoice-pk accent corpus")
    ps.add_argument("--repeat-own", type=int, default=1, help="finetune: repeat your own rows N x (with --corpus)")
    ps.add_argument("--max-repeat-text", type=int, default=10, help="finetune: cap identical sentences per corpus")
    ps.add_argument("--with-finetuned", action="store_true", help="attach the finetune kernel's output")
    ps.add_argument("--utmos", action="store_true",
                    help="eval: also score UTMOS naturalness (runs tarepan/SpeechMOS code via torch.hub)")
    ps.add_argument("--accelerator", default="NvidiaTeslaT4")
    ps.add_argument("--no-run", action="store_true")
    ps.add_argument("--wait", action="store_true", help="poll until finished, then fetch outputs")
    ps.add_argument("--poll", type=int, default=60)
    ps.set_defaults(func=cmd_push)

    st = sub.add_parser("status")
    st.add_argument("kind", choices=list(KERNELS))
    st.set_defaults(func=cmd_status)
    fe = sub.add_parser("fetch")
    fe.add_argument("kind", choices=list(KERNELS))
    fe.add_argument("--with-audio", action="store_true", help="eval: also download every generated WAV")
    fe.set_defaults(func=cmd_fetch)

    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a.func(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
