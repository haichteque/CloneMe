from myvoice.text import chunk_text, normalize_text


def test_empty():
    assert chunk_text("   \n ") == []


def test_short_text_single_chunk():
    assert chunk_text("Hello world. How are you?") == ["Hello world. How are you?"]


def test_packs_sentences_under_limit():
    text = " ".join(f"This is sentence number {i}." for i in range(40))
    chunks = chunk_text(text, max_chars=120)
    assert all(len(c) <= 120 for c in chunks)
    assert len(chunks) > 1
    # Nothing lost, order preserved.
    assert normalize_text(" ".join(chunks)) == normalize_text(text)


def test_long_sentence_split_at_clauses_then_words():
    long = "word " * 120 + "end, " + "more words here " * 20
    chunks = chunk_text(long, max_chars=100)
    assert all(0 < len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == long.split()


def test_pathological_token():
    chunks = chunk_text("x" * 500, max_chars=100)
    assert all(len(c) <= 100 for c in chunks) and "".join(chunks) == "x" * 500


def test_language_limits():
    text = "这是一个句子。" * 40
    assert all(len(c) <= 82 for c in chunk_text(text, "zh-cn"))
