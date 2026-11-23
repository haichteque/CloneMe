"""Templates for the three Kaggle notebooks (app, eval, finetune).

``scripts/kaggle_ops.py`` renders these with run parameters and pushes them. ``python kaggle/notebooks.py``
writes default renders to kaggle/<kind>/notebook.ipynb for inspection or manual upload.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

BOOTSTRAP = r'''
# --- MyVoice AI bootstrap: locate the source dataset, install dependencies -------------------
import os, sys, subprocess, pathlib, zipfile, shutil

INPUT = pathlib.Path("/kaggle/input")
WORK = pathlib.Path("/kaggle/working")

def dataset_dir(slug):
    # Kaggle mounts datasets/kernel outputs at /kaggle/input/<slug> (or a nested owner path).
    for p in sorted(INPUT.rglob(slug)):
        if p.is_dir():
            return p
    return None

def unpack(folder):
    # Datasets uploaded with --dir-mode zip may expose sub-folders as .zip files: extract them.
    if folder is None:
        return None
    zips = list(folder.rglob("*.zip"))
    if not zips:
        return folder
    dst = WORK / "unpacked" / folder.name
    shutil.copytree(folder, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            sub = z.stem + "/"
            target = dst / z.relative_to(folder).parent
            zf.extractall(target if all(n.startswith(sub) for n in names) else target / z.stem)
    return dst

SRC_DS = unpack(dataset_dir("myvoice-src"))
if SRC_DS is None or not (SRC_DS / "myvoice" / "__init__.py").is_file():
    raise RuntimeError("Attach the '<you>/myvoice-src' dataset (python scripts/kaggle_ops.py upload-src)")
CODE = WORK / "myvoice_code"   # writable copy of the source
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(SRC_DS, CODE, ignore=shutil.ignore_patterns("__pycache__"))
sys.path.insert(0, str(CODE))
os.environ["PYTHONPATH"] = str(CODE) + os.pathsep + os.environ.get("PYTHONPATH", "")

PIP = ["pip", "install", "-q", "coqui-tts[codec]==0.28.0", "six", "noisereduce>=3.0", "pysbd", "python-dotenv",
       "librosa>=0.11", "soundfile", "pyyaml", "jiwer", "pandas<3", "matplotlib"] + EXTRA_PIP
subprocess.run(PIP, check=True)

# XTTS-v2 licence (Coqui Public Model License, non-commercial). Rendered from your local .env.
os.environ["COQUI_TOS_AGREED"] = COQUI_TOS_AGREED
if COQUI_TOS_AGREED != "1":
    print("WARNING: COQUI_TOS_AGREED is not 1 - set it to accept https://coqui.ai/cpml so the model can download.")

import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

def run(cmd):
    # Run a command, streaming its output into the notebook log; raise on failure.
    print("$", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.Popen(list(map(str, cmd)), cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"command failed with exit code {proc.returncode}")

# Optional inputs: the user's recordings and fine-tuned checkpoints (output of the finetune kernel).
RECORDINGS = unpack(dataset_dir("myvoice-recordings"))
if RECORDINGS is not None and (RECORDINGS / "my_voice").is_dir():
    RECORDINGS = RECORDINGS / "my_voice"
FINETUNED = None
for p in sorted(INPUT.rglob("vocab.json")):
    if p.parent.parent.name == "finetuned":
        FINETUNED = p.parent.parent
        break
if FINETUNED:
    os.environ["MYVOICE_FINETUNED_DIR"] = str(FINETUNED)
print("source:", SRC_DS, "| recordings:", RECORDINGS, "| fine-tuned checkpoints:", FINETUNED)
'''

APP_CELLS = [
    "# MyVoice AI – web app on a Kaggle GPU\n"
    "Run all cells, then open the public **gradio.live** link printed below. "
    "The session stays alive while this notebook runs. Stop it when you are done to save GPU quota.\n\n"
    "Requires: GPU accelerator, Internet ON, dataset `myvoice-src` attached.",
    "code:EXTRA_PIP = ['gradio>=5,<7']\nCOQUI_TOS_AGREED = {tos!r}\n" + BOOTSTRAP,
    "code:from myvoice.app import main\nmain(['--share', '--host', '0.0.0.0'])",
]

EVAL_CELLS = [
    "# MyVoice AI – recording duration & quality experiments\n"
    "Generates speech for every speaker × reference length × recording condition × sentence, scores it "
    "(SECS speaker similarity, Whisper WER, UTMOS naturalness) and writes `results.csv`, charts and `report.md` "
    "to the output.",
    "code:EXTRA_PIP = []\nCOQUI_TOS_AGREED = {tos!r}\n" + BOOTSTRAP,
    "code:import yaml\n"
    "CONFIG = {config!r}\n"
    "FT_MODEL = {ft_name!r}       # fine-tuned checkpoint name to compare against ('' = none)\n"
    "FT_SPEAKER = {ft_speaker!r}  # own-speaker id it was trained on\n"
    "UTMOS = {utmos!r}  # UTMOS fetches third-party code (tarepan/SpeechMOS) via torch.hub\n"
    "cfg = yaml.safe_load(open(CODE / 'myvoice' / 'eval' / 'configs' / f'{{CONFIG}}.yaml'))\n"
    "cfg.setdefault('metrics', {{}})['utmos'] = UTMOS\n"
    "if RECORDINGS is not None and (RECORDINGS / 'eval').is_dir():\n"
    "    cfg['speakers']['own'] = {{'enabled': True, 'dir': str(RECORDINGS / 'eval')}}\n"
    "if FT_MODEL and FINETUNED is not None and (FINETUNED / FT_MODEL).is_dir():\n"
    "    cfg['finetuned'] = {{FT_SPEAKER: str(FINETUNED / FT_MODEL)}}\n"
    "cfg_path = WORK / 'eval_config.yaml'\n"
    "yaml.safe_dump(cfg, open(cfg_path, 'w'), sort_keys=False)\n"
    "print(yaml.safe_dump(cfg, sort_keys=False))",
    "code:OUT = WORK / 'eval' / cfg['run_name']\n"
    "run([sys.executable, '-m', 'myvoice.eval.run', '--config', cfg_path, '--out', OUT])",
    "code:from IPython.display import Markdown, display\n"
    "display(Markdown((OUT / 'report.md').read_text()))\n"
    "shutil.rmtree(WORK / 'myvoice_code', ignore_errors=True)  # keep the output small",
]

FINETUNE_CELLS = [
    "# MyVoice AI – fine-tune XTTS-v2 on your voice\n"
    "Transcribes and segments your recordings (Whisper), fine-tunes the XTTS GPT decoder, then exports "
    "a compact checkpoint to `finetuned/<name>/` in the output.\n\n"
    "Requires: GPU, Internet ON, datasets `myvoice-src` and `myvoice-recordings` (with a `finetune/` folder of "
    "5–20 minutes of clean speech).",
    "code:EXTRA_PIP = ['faster-whisper>=1.1', 'tensorboard', 'nvidia-cublas-cu12', 'nvidia-cudnn-cu12']\n"
    "COQUI_TOS_AGREED = {tos!r}\n" + BOOTSTRAP,
    "code:NAME = {ft_name!r}\nEPOCHS = {epochs}\nBATCH = {batch}\nGRAD_ACCUM = {grad_accum}\nLANG = 'en'\n"
    "BASE = {base!r}                      # continue from this fine-tuned checkpoint ('' = stock XTTS-v2)\n"
    "CORPUS = {corpus!r}                  # also train on the myvoice-pk accent corpus\n"
    "REPEAT_OWN = {repeat_own}            # repeat your own rows N x in training\n"
    "MAX_REPEAT_TEXT = {max_repeat_text}  # cap identical sentences from other speakers (0 = no cap)\n"
    "assert RECORDINGS is not None and (RECORDINGS / 'finetune').is_dir(), 'attach myvoice-recordings with a finetune/ folder'\n"
    "DATA = WORK / 'ft_data'\n"
    "# CTranslate2 (faster-whisper) needs CUDA 12 cuBLAS/cuDNN, which Kaggle's image may lack: use the pip wheels.\n"
    "import glob, site\n"
    "_libs = [d for sp in site.getsitepackages() for d in glob.glob(sp + '/nvidia/*/lib')]\n"
    "os.environ['LD_LIBRARY_PATH'] = os.pathsep.join(_libs + [os.environ.get('LD_LIBRARY_PATH', '')])\n"
    "cmd = [sys.executable, '-m', 'myvoice.finetune.prepare', '--input', RECORDINGS / 'finetune', '--out', DATA,\n"
    "       '--language', LANG, '--whisper', 'large-v3']\n"
    "if CORPUS:\n"
    "    PK = unpack(dataset_dir('myvoice-pk'))\n"
    "    assert PK is not None, 'attach the myvoice-pk dataset (kaggle_ops.py upload-corpus)'\n"
    "    cmd += ['--corpus', PK, '--repeat-own', REPEAT_OWN, '--max-repeat-text', MAX_REPEAT_TEXT]\n"
    "run(cmd)",
    "code:# Kaggle's T4 option exposes 2 GPUs; Coqui's Trainer refuses to start unless one is chosen.\n"
    "os.environ['CUDA_VISIBLE_DEVICES'] = '0'\n"
    "cmd = [sys.executable, '-m', 'myvoice.finetune.train', '--data', DATA, '--name', NAME, '--out', WORK / 'finetuned',\n"
    "       '--epochs', EPOCHS, '--batch-size', BATCH, '--grad-accum', GRAD_ACCUM, '--language', LANG, '--cleanup']\n"
    "BASE_DIR = None\n"
    "if BASE:\n"
    "    MODELS = unpack(dataset_dir('myvoice-models'))\n"
    "    BASE_DIR = MODELS / BASE if MODELS is not None else None\n"
    "    if MODELS is not None and not (BASE_DIR / 'model.pth').is_file() and (MODELS / 'model.pth').is_file():\n"
    "        BASE_DIR = MODELS  # Kaggle auto-extracts the uploaded zip, so files sit at the dataset root\n"
    "    assert BASE_DIR is not None and (BASE_DIR / 'model.pth').is_file(), f'attach myvoice-models containing {{BASE}}/model.pth'\n"
    "    own = sorted(DATA.glob('wavs/me__*.wav'), key=lambda f: f.stat().st_size)  # your own voice as the reference\n"
    "    cmd += ['--init-ckpt', BASE_DIR] + (['--reference', own[-1]] if own else [])\n"
    "run(cmd)",
    "code:# Side-by-side samples: pretrained zero-shot vs fine-tuned, same reference and seed\n"
    "import json\n"
    "ref = WORK / 'finetuned' / NAME / 'reference.wav'\n"
    "models = [('pretrained', 'pretrained')] + ([('base', str(BASE_DIR))] if BASE_DIR else [])\n"
    "models += [('finetuned', str(WORK / 'finetuned' / NAME))]\n"
    "for tag, model in models:\n"
    "    run([sys.executable, '-m', 'myvoice.cli', 'synth', '--consent', '--ref', ref, '--ckpt', model, '--seed', 0,\n"
    "         '--text', 'This is a test of my fine-tuned voice. How natural does it sound to you?',\n"
    "         '--out', WORK / 'samples' / f'{{tag}}.wav'])\n"
    "print(json.dumps(json.load(open(WORK / 'finetuned' / NAME / 'train_info.json')), indent=2))\n"
    "shutil.rmtree(WORK / 'myvoice_code', ignore_errors=True)\nshutil.rmtree(DATA, ignore_errors=True)",
]

TEMPLATES = {"app": APP_CELLS, "eval": EVAL_CELLS, "finetune": FINETUNE_CELLS}

DEFAULTS = {
    "tos": "0",
    "config": "default",
    "ft_name": "my-voice",
    "ft_speaker": "me",
    "epochs": 10,
    "batch": 4,
    "grad_accum": 1,
    "utmos": False,
    "base": "",
    "corpus": False,
    "repeat_own": 1,
    "max_repeat_text": 0,
}


def _cell(src: str) -> dict:
    if src.startswith("code:"):
        body = textwrap.dedent(src[5:]).strip("\n")
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": body.splitlines(keepends=True)}
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def render(kind: str, **params) -> dict:
    p = {**DEFAULTS, **params}
    cells = []
    for c in TEMPLATES[kind]:
        if c.startswith("code:"):
            head, rest = c.split("\n", 1) if "\n" in c else (c, "")
            # Only the parameter lines (before BOOTSTRAP) and the explicit cells use str.format.
            if BOOTSTRAP in c:
                pre = c[: c.index(BOOTSTRAP)]
                c = pre.format(**p) + BOOTSTRAP
            else:
                c = c.format(**p)
        cells.append(_cell(c))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(kind: str, folder: Path, **params) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "notebook.ipynb"
    path.write_text(json.dumps(render(kind, **params), indent=1), encoding="utf-8")
    return path


if __name__ == "__main__":
    here = Path(__file__).parent
    for k in TEMPLATES:
        print(write(k, here / k))
