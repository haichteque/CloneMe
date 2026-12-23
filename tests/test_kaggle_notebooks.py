"""Kaggle notebook templates render to valid Python, and the bootstrap finds zipped dataset folders."""

import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("nbt", ROOT / "kaggle" / "notebooks.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)


def test_all_notebooks_render_and_compile():
    for kind in nb.TEMPLATES:
        rendered = nb.render(kind, tos="1", config="quick", ft_name="x", ft_speaker="me", epochs=2, batch=2, grad_accum=1)
        code = ["".join(c["source"]) for c in rendered["cells"] if c["cell_type"] == "code"]
        assert code, kind
        for i, src in enumerate(code):
            compile(src, f"{kind}[{i}]", "exec")
        assert "COQUI_TOS_AGREED = '1'" in code[0]


def _bootstrap_helpers(input_dir: Path, work_dir: Path) -> dict:
    """Exec only the path helpers of BOOTSTRAP, pointed at temp dirs instead of /kaggle."""
    src = nb.BOOTSTRAP[: nb.BOOTSTRAP.index("SRC_DS =")]
    src = src.replace('pathlib.Path("/kaggle/input")', f"pathlib.Path({str(input_dir)!r})")
    src = src.replace('pathlib.Path("/kaggle/working")', f"pathlib.Path({str(work_dir)!r})")
    ns: dict = {}
    exec(src, ns)
    return ns


def test_unpack_handles_kaggle_cli_zip_layout(tmp_path):
    # The Kaggle CLI (dir-mode zip) archives each sub-folder's *contents* as <folder>.zip.
    ds = tmp_path / "input" / "datasets" / "someone" / "myvoice-src"
    ds.mkdir(parents=True)
    (ds / "requirements.txt").write_text("x")
    shutil.make_archive(str(ds / "cloneme"), "zip", str(ROOT / "cloneme"))
    h = _bootstrap_helpers(tmp_path / "input", tmp_path / "work")
    found = h["dataset_dir"]("myvoice-src")
    assert found == ds
    out = h["unpack"](found)
    assert (out / "cloneme" / "__init__.py").is_file()
    assert (out / "cloneme" / "eval" / "configs" / "default.yaml").is_file()
    assert (out / "requirements.txt").is_file()


def test_unpack_passthrough_when_already_extracted(tmp_path):
    ds = tmp_path / "input" / "myvoice-recordings" / "eval" / "me"
    ds.mkdir(parents=True)
    h = _bootstrap_helpers(tmp_path / "input", tmp_path / "work")
    root = h["dataset_dir"]("myvoice-recordings")
    assert h["unpack"](root) == root
    assert h["dataset_dir"]("missing") is None


def test_finetune_notebook_with_base_and_corpus_compiles():
    rendered = nb.render("finetune", tos="1", ft_name="my-voice-pk", base="my-voice", corpus=True, repeat_own=4,
                         max_repeat_text=10)
    code = "\n".join("".join(c["source"]) for c in rendered["cells"] if c["cell_type"] == "code")
    for i, c in enumerate(rendered["cells"]):
        if c["cell_type"] == "code":
            compile("".join(c["source"]), f"ft[{i}]", "exec")
    assert "BASE = 'my-voice'" in code and "CORPUS = True" in code and "REPEAT_OWN = 4" in code
    assert "--init-ckpt" in code and "--corpus" in code and "myvoice-pk" in code
