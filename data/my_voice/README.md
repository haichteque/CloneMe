# Your recordings (git-ignored)

```
eval/<name>/       for experiments: ≥ 47 s of clean speech per speaker, in one file or many
                   (the first ~32 s become the reference pool, the rest is held out for scoring)
finetune/          optional, for fine-tuning: 5–20 minutes of clean speech, any number of files
```

Loose files directly in `eval/` are treated as a speaker named `me`.

Recording tips: use a quiet room with no music or TV, keep a constant distance of 15–30 cm from the mic, and
speak naturally with varied sentences (read an article aloud). Keep the level loud enough without clipping. WAV or
FLAC are best; MP3 and OGG also work.

Upload to Kaggle (private dataset) with `python scripts/kaggle_ops.py upload-voice`.
