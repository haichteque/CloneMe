from types import SimpleNamespace as W

from cloneme.finetune.prepare import MAX_SEG_S, segment_words


def test_sentence_boundaries():
    words = [W(word=" Hello", start=0.5, end=0.9), W(word=" world.", start=1.0, end=1.6),
             W(word=" This", start=2.0, end=2.3), W(word=" is", start=2.35, end=2.5),
             W(word=" fine!", start=2.6, end=3.4)]
    segs = segment_words(words, 4.0)
    assert [t for _, _, t in segs] == ["Hello world.", "This is fine!"]
    (s1, e1, _), (s2, e2, _) = segs
    assert s1 < 0.5 and e1 <= s2 and e2 <= 4.0  # padded, non-overlapping, inside the file


def test_run_on_speech_is_capped():
    words = [W(word=f" w{i}", start=i * 0.5, end=i * 0.5 + 0.4) for i in range(60)]
    segs = segment_words(words, 31.0)
    assert len(segs) >= 3
    assert all(e - s <= MAX_SEG_S + 0.5 for s, e, _ in segs)


def test_too_short_segments_dropped():
    words = [W(word=" Hi.", start=0.0, end=0.3), W(word=" Okay", start=2.0, end=2.4),
             W(word=" then, see you soon.", start=2.5, end=3.6)]
    assert [t for _, _, t in segment_words(words, 4.0)] == ["Okay then, see you soon."]


def test_cap_repeated_text_exempts_own_speaker():
    from cloneme.finetune.prepare import cap_repeated_text

    rows = [(f"w{i}.wav", "Please call Stella.", f"s{i}") for i in range(5)]
    rows += [(f"me{i}.wav", "please call stella", "me") for i in range(3)]
    kept = cap_repeated_text(rows, 2, exempt_speaker="me")
    assert sum(r[2] != "me" for r in kept) == 2
    assert sum(r[2] == "me" for r in kept) == 3
    assert len(cap_repeated_text(rows, 0)) == len(rows)


def test_split_rows_repeats_own_in_train_only():
    from cloneme.finetune.prepare import split_rows

    rows = [(f"o{i}.wav", f"own {i}", "me") for i in range(10)] + [(f"p{i}.wav", f"pk {i}", "pk1") for i in range(30)]
    train, ev = split_rows(rows, 0.1, "me", 3)
    n_own_eval = sum(r[2] == "me" for r in ev)
    assert len(ev) == 4
    assert not set(train) & set(ev)
    assert sum(r[2] == "me" for r in train) == 3 * (10 - n_own_eval)
    assert sum(r[2] == "pk1" for r in train) == 30 - (len(ev) - n_own_eval)


def test_speaker_for_uses_parent_folder(tmp_path):
    from cloneme.finetune.prepare import _speaker_for

    root = tmp_path / "pk"
    f = root / "saa" / "urdu1" / "urdu1.mp3"
    assert _speaker_for(f, root, "me", True) == "urdu1"
    assert _speaker_for(root / "a.wav", root, "me", True) == "pk"
    assert _speaker_for(f, root, "me", False) == "me"
