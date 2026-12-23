import pytest

from cloneme.finetune.train import seed_base_checkpoint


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


def test_export_best_so_far_exports_and_frees_disk(tmp_path):
    torch = pytest.importorskip("torch")
    from cloneme.finetune.train import export_best_so_far

    run = tmp_path / "run"
    run.mkdir()
    for i in (1, 2):
        torch.save({"model": {"xtts.w": torch.ones(2)}, "optimizer": torch.zeros(100)}, run / f"best_model_{i}.pth")
    dest = tmp_path / "out"
    assert export_best_so_far(run, dest) is not None
    assert not list(run.glob("best_model*.pth"))
    out = torch.load(dest / "model.pth", weights_only=False)["model"]
    assert "w" in out and out["w"].dtype == torch.float16
    assert export_best_so_far(run, dest) is None  # nothing new -> keeps the previous export
