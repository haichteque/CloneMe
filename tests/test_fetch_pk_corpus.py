import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("fetch_pk", ROOT / "scripts" / "fetch_pk_corpus.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

PLACES = '''
<div class="panel"><h4 class="panel-title">
  karachi
  <span class="badge">2</span></h4>
  <div id="collapsekarachi"><div class="panel-body">
    <a href="https://accent.gmu.edu/samples/urdu1/" class="list-group-item">urdu1</a>
    <a href="https://accent.gmu.edu/samples/sindhi1/" class="list-group-item">sindhi1</a>
  </div></div></div></div>
<div class="panel"><h4 class="panel-title">
  paris
  <span class="badge">1</span></h4>
  <div id="collapseparis"><div class="panel-body">
    <a href="https://accent.gmu.edu/samples/french3/" class="list-group-item">french3</a>
  </div></div></div></div>
'''


def test_parse_places_keeps_only_pakistani_places():
    assert fp.parse_places(PLACES) == {"urdu1": {"karachi"}, "sindhi1": {"karachi"}}


def test_select_cv_rows_caps_per_speaker():
    rows = [{"client_id": "a", "accents": "South Asia"}, {"client_id": "a", "accents": "Pakistan"},
            {"client_id": "b", "accents": "England"}, {"client_id": "c", "accents": "south asia (India, Pakistan)"}]
    got = fp.select_cv_rows(rows, r"south\s*asia|pakistan", max_per_speaker=1, max_clips=10)
    assert [r["client_id"] for r in got] == ["a", "c"]


def test_select_urdu_rows_filters_and_caps():
    def row(spk, dur, conf):
        return {"Speaker_id": spk, "Duration_seconds": dur, "Confidence_score": conf, "Audio_Clip": f"{spk}_{dur}.wav"}

    rows = [row("S1", 5, 0.99), row("S1", 6, 0.98), row("S1", 4, 0.97), row("S2", 1, 0.99),
            row("S2", 20, 0.99), row("S3", 5, 0.5), row("S4", 8, 0.96)]
    got = fp.select_urdu_rows(rows, max_per_speaker=2, max_seconds=100)
    assert {r["Speaker_id"] for r in got} == {"S1", "S4"}
    assert sum(r["Speaker_id"] == "S1" for r in got) == 2
    assert sum(float(r["Duration_seconds"]) for r in fp.select_urdu_rows(rows, 2, 10)) <= 10
