"""Download Pakistani speakers of English for the accent fine-tune.

    python scripts/fetch_pk_corpus.py saa                      # Speech Accent Archive (CC BY-NC-SA 4.0)
    python scripts/fetch_pk_corpus.py cv --dir <extracted cv-corpus>/en --max-clips 1500   # Common Voice, South Asian accent
    python scripts/fetch_pk_corpus.py urdu --max-hours 2        # UrduSpeech Pakistani-accented English (CC BY 4.0)
    python scripts/fetch_pk_corpus.py summary                  # speakers / minutes per source

Audio lands in ``data/pk_corpus/<source>/<speaker_id>/*.mp3`` (git-ignored, never redistributed) and
``data/pk_corpus/manifest.csv`` records where each file came from.  IDEA (dialectsarchive.com) is NOT
fetched: its terms forbid copying or distributing the sound files.
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "pk_corpus"
SAA = "https://accent.gmu.edu"
UA = "cloneme-ai-research/0.1 (non-commercial accent research; polite crawler)"
# Place panels on /places that denote Pakistan or a Pakistani city.
PK_PLACES = {
    "pakistan", "karachi", "lahore", "islamabad", "rawalpindi", "peshawar", "quetta", "multan", "faisalabad",
    "sialkot", "sargodha", "gujranwala", "bahawalpur", "abbottabad", "sukkur", "mardan", "gujrat", "jhelum",
}
# Place panel -> speaker ids, e.g. <h4 ...>karachi<span class="badge">9</span>...<a ...>urdu1</a>...
_PANEL = re.compile(
    r'<h4 class="panel-title">\s*(.*?)\s*<span class="badge">\d+</span>.*?<div class="panel-body">(.*?)</div>\s*</div>\s*</div>',
    re.S,
)
_SPEAKER_LINK = re.compile(r'<a [^>]*href="[^"]*/samples/([a-z_]+\d+)/?"[^>]*>', re.I)
_SPEAKER_TEXT = re.compile(r">\s*([a-z_]+\d+)\s*</a>")


def parse_places(page_html: str, places: set[str] = PK_PLACES) -> dict[str, set[str]]:
    """{speaker_id: {place, ...}} for the panels on the SAA /places page that are in ``places``."""
    out: dict[str, set[str]] = {}
    for name, body in _PANEL.findall(page_html):
        name = html.unescape(re.sub(r"<[^>]+>", "", name)).strip().lower()
        if name not in places:
            continue
        for sid in _SPEAKER_TEXT.findall(body):
            out.setdefault(sid, set()).add(name)
    return out


def _get(url: str, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network flakiness, retry then re-raise
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} for {url}: {e}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _append_manifest(rows: list[dict]) -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    path = CORPUS / "manifest.csv"
    known: set[str] = set()
    if path.is_file():
        with open(path, encoding="utf-8", newline="") as fh:
            known = {r["file"] for r in csv.DictReader(fh)}
    new = [r for r in rows if r["file"] not in known]
    if not new:
        return
    write_header = not path.is_file()
    with open(path, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "speaker", "file", "detail", "license"])
        if write_header:
            w.writeheader()
        w.writerows(new)


def cmd_saa(a: argparse.Namespace) -> None:
    print("Fetching the SAA place index …")
    speakers = parse_places(_get(f"{SAA}/places").decode("utf-8", errors="replace"))
    ids = sorted(speakers)
    print(f"{len(ids)} speakers born in Pakistan: {', '.join(ids)}")
    if a.limit:
        ids = ids[: a.limit]
    rows = []
    for i, sid in enumerate(ids, 1):
        dest = CORPUS / "saa" / sid / f"{sid}.mp3"
        if not dest.is_file() or dest.stat().st_size == 0:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.write_bytes(_get(f"{SAA}/audio/{sid}.mp3"))
            except Exception as e:  # noqa: BLE001
                print(f"  skip {sid}: {e}", file=sys.stderr)
                continue
            time.sleep(a.delay)
        print(f"[{i}/{len(ids)}] {sid}")
        rows.append({"source": "saa", "speaker": sid, "file": str(dest.relative_to(CORPUS)).replace("\\", "/"),
                     "detail": "|".join(sorted(speakers[sid])), "license": "CC BY-NC-SA 4.0"})
    _append_manifest(rows)
    print(f"Done. Audio in {CORPUS / 'saa'}")


def select_cv_rows(rows, accent_pattern: str, max_per_speaker: int, max_clips: int) -> list[dict]:
    """Pick Common Voice rows whose accent matches, capped per speaker so no one voice dominates."""
    pat = re.compile(accent_pattern, re.I)
    seen: dict[str, int] = {}
    out: list[dict] = []
    for r in rows:
        if not pat.search(r.get("accents") or r.get("accent") or ""):
            continue
        cid = r["client_id"]
        if seen.get(cid, 0) >= max_per_speaker:
            continue
        seen[cid] = seen.get(cid, 0) + 1
        out.append(r)
        if len(out) >= max_clips:
            break
    return out


def cmd_cv(a: argparse.Namespace) -> None:
    """Ingest an already-downloaded Common Voice English release (CC0); download it from Mozilla yourself."""
    import hashlib
    import shutil

    root = Path(a.dir)
    tsv = root / a.tsv
    if not tsv.is_file() or not (root / "clips").is_dir():
        sys.exit(f"Expected {tsv} and {root / 'clips'} (extract the Common Voice English release first).")
    with open(tsv, encoding="utf-8", newline="") as fh:
        rows = select_cv_rows(csv.DictReader(fh, delimiter="\t"), a.accent, a.max_per_speaker, a.max_clips)
    print(f"{len(rows)} clips match accent /{a.accent}/")
    out_rows = []
    for r in rows:
        spk = "cv_" + hashlib.sha1(r["client_id"].encode()).hexdigest()[:10]  # pseudonymous speaker id
        src = root / "clips" / r["path"]
        dest = CORPUS / "cv" / spk / r["path"]
        if not src.is_file():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        out_rows.append({"source": "cv", "speaker": spk, "file": str(dest.relative_to(CORPUS)).replace("\\", "/"),
                         "detail": r.get("accents") or r.get("accent") or "", "license": "CC0"})
    _append_manifest(out_rows)
    print(f"Copied {len(out_rows)} clips to {CORPUS / 'cv'}")


HF = "https://huggingface.co"
URDU_REPO = "ASLP-lab/UrduSpeech"
URDU_ROOT = "corpus/US-EngPk"
# Categories dominated by laughter, music, dubbing or stage noise: poor TTS training material.
URDU_SKIP = {"comedy_show", "drama", "film", "poetry", "proses"}


def select_urdu_rows(rows, max_per_speaker: int, max_seconds: float, min_conf: float = 0.95,
                     min_s: float = 2.0, max_s: float = 11.0) -> list[dict]:
    """Choose confident transcripts of clean-length clips, capped per speaker and in total duration."""
    per: dict[str, int] = {}
    total = 0.0
    out = []
    for r in sorted(rows, key=lambda r: -float(r.get("Confidence_score") or 0)):
        dur = float(r.get("Duration_seconds") or 0)
        if float(r.get("Confidence_score") or 0) < min_conf or not (min_s <= dur <= max_s):
            continue
        spk = r["Speaker_id"]
        if per.get(spk, 0) >= max_per_speaker or total + dur > max_seconds:
            continue
        per[spk] = per.get(spk, 0) + 1
        total += dur
        out.append(r)
    return out


def cmd_urdu(a: argparse.Namespace) -> None:
    import json

    tree = json.loads(_get(f"{HF}/api/datasets/{URDU_REPO}").decode("utf-8"))
    names = [x["rfilename"] for x in tree["siblings"] if x["rfilename"].startswith(URDU_ROOT)]
    jsonls = [n for n in names if n.endswith("_final_transcription.jsonl") and "/short/" in n
              and n.split("/")[-2] not in URDU_SKIP]
    rows = []
    for n in jsonls:
        cat = n.split("/")[-2]
        for line in _get(f"{HF}/datasets/{URDU_REPO}/resolve/main/{n}").decode("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["_dir"] = n.rsplit("/", 1)[0] + "/audio"
                r["_cat"] = cat
                rows.append(r)
    print(f"{len(rows)} candidate clips in {len(jsonls)} categories")
    picked = select_urdu_rows(rows, a.max_per_speaker, a.max_hours * 3600)
    print(f"selected {len(picked)} clips, {sum(float(r['Duration_seconds']) for r in picked) / 60:.1f} min, "
          f"{len({r['Speaker_id'] for r in picked})} diarized speaker labels")
    manifest = []
    for i, r in enumerate(picked, 1):
        spk = f"ur_{r['Speaker_id'].lower()}_{r['_cat']}"  # diarization labels repeat across categories
        dest = CORPUS / "urdu" / spk / r["Audio_Clip"]
        if not dest.is_file() or dest.stat().st_size == 0:
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                dest.write_bytes(_get(f"{HF}/datasets/{URDU_REPO}/resolve/main/{r['_dir']}/{r['Audio_Clip']}"))
            except Exception as e:  # noqa: BLE001
                print(f"  skip {r['Audio_Clip']}: {e}", file=sys.stderr)
                continue
        if i % 50 == 0:
            print(f"[{i}/{len(picked)}]")
        manifest.append({"source": "urdu", "speaker": spk, "file": str(dest.relative_to(CORPUS)).replace("\\", "/"),
                         "detail": r.get("Transcription", ""), "license": "CC BY 4.0 (Haq et al. 2026, UrduSpeech)"})
    _append_manifest(manifest)
    print(f"Done. Audio in {CORPUS / 'urdu'}")


def cmd_summary(_a: argparse.Namespace) -> None:
    import soundfile as sf

    per_source: dict[str, list[float]] = {}
    speakers: dict[str, set[str]] = {}
    for f in sorted(CORPUS.rglob("*")):
        if f.suffix.lower() not in {".mp3", ".wav", ".flac", ".ogg", ".m4a"} or "idea_local_only" in f.parts:
            continue
        rel = f.relative_to(CORPUS).parts
        try:
            secs = sf.info(str(f)).duration
        except Exception:  # noqa: BLE001 - e.g. m4a unsupported by libsndfile
            continue
        per_source.setdefault(rel[0], []).append(secs)
        speakers.setdefault(rel[0], set()).add(rel[1] if len(rel) > 2 else rel[0])
    if not per_source:
        print(f"No audio under {CORPUS}")
        return
    for src, durs in per_source.items():
        print(f"{src}: {len(durs)} files, {len(speakers[src])} speakers, {sum(durs) / 60:.1f} min")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("saa")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--delay", type=float, default=0.5, help="seconds between downloads")
    s.set_defaults(func=cmd_saa)
    c = sub.add_parser("cv")
    c.add_argument("--dir", required=True, help="extracted Common Voice 'en' folder (has clips/ and validated.tsv)")
    c.add_argument("--tsv", default="validated.tsv")
    c.add_argument("--accent", default=r"south\s*asia|pakistan")
    c.add_argument("--max-per-speaker", type=int, default=30)
    c.add_argument("--max-clips", type=int, default=1500, help="~5 s each: 1500 clips is roughly 2 h")
    c.set_defaults(func=cmd_cv)
    u = sub.add_parser("urdu")
    u.add_argument("--max-hours", type=float, default=2.0)
    u.add_argument("--max-per-speaker", type=int, default=40)
    u.set_defaults(func=cmd_urdu)
    sub.add_parser("summary").set_defaults(func=cmd_summary)
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    a.func(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
