import pytest

from myvoice.finetune.train import seed_base_checkpoint


def test_seed_base_checkpoint_copies_files(tmp_path):
    src = tmp_path / "my-voice"
    src.mkdir()
    for n in ("model.pth", "vocab.json", "config.json"):
        (src / n).write_text(n)
    base = seed_base_checkpoint(src, tmp_path / "work")
    assert base == tmp_path / "work" / "run" / "training" / "XTTS_v2.0_original_model_files"
    assert (base / "model.pth").read_text() == "model.pth"


def test_seed_base_checkpoint_requires_all_files(tmp_path):
    src = tmp_path / "x"
    src.mkdir()
    (src / "model.pth").write_text("m")
    with pytest.raises(SystemExit):
        seed_base_checkpoint(src, tmp_path / "w")
