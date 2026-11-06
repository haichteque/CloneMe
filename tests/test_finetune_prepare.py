from types import SimpleNamespace as W

from myvoice.finetune.prepare import MAX_SEG_S, segment_words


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
