"""Aggregate experiment results into tables, charts and a markdown report.

    python -m myvoice.eval.report outputs/eval/full
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

# Reference palette (dataviz skill, light mode). Categorical order is fixed, never cycled.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3de"
BASELINE = "#8a8984"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
# Ordinal blue ramp (cleanest = darkest), starting no lighter than step 250 for 2:1 on light surface.
ORDINAL_BLUE = ["#104281", "#256abf", "#5598e7", "#86b6ef"]


# ------------------------------------------------------------------------------------- helpers
def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                cells.append("–" if math.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _pivot(df: pd.DataFrame, metric: str, order: list[str]) -> pd.DataFrame:
    pv = df.pivot_table(index="condition", columns="duration_s", values=metric, aggfunc="mean")
    pv = pv.reindex([c for c in order if c in pv.index])
    pv.columns = [f"{c:g} s" for c in pv.columns]
    return pv.reset_index()


def _style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT_PRIMARY)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def _condition_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split conditions into an SNR ladder (clean + plain white noise) and 'other conditions'."""
    meta = df.drop_duplicates("condition").set_index("condition")
    ladder, other = [], []
    for c, r in meta.iterrows():
        plain_white = r["noise"] == "white" and not int(r["denoise"]) and not int(r["telephone"])
        if c == "clean":
            continue
        (ladder if plain_white else other).append(c)
    ladder.sort(key=lambda c: -float(meta.loc[c, "snr_target_db"]))
    ladder = (["clean"] if "clean" in meta.index else []) + ladder
    ref10 = [c for c in ladder if "10" in c][:1]
    other = (["clean"] if "clean" in meta.index else []) + ref10 + sorted(other)
    return ladder, other


# ------------------------------------------------------------------------------------- charts
def condition_colors(ladder: list[str], other: list[str]) -> dict[str, str]:
    """One colour per condition across every chart: ordinal blues for the SNR ladder (clean = darkest),
    then fixed categorical slots (skipping blue, which the ladder owns) for the remaining conditions."""
    colors = {c: ORDINAL_BLUE[min(i, len(ORDINAL_BLUE) - 1)] for i, c in enumerate(ladder)}
    slots = iter(CATEGORICAL[1:])
    for c in other:
        if c not in colors:
            colors[c] = next(slots, CATEGORICAL[-1])
    return colors


def _place_end_labels(ax, labels: list[list], min_gap_frac: float = 0.06) -> None:
    """Direct labels at line ends, nudged vertically so neighbours never overlap."""
    if not labels:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    labels.sort(key=lambda t: t[0])
    ys = [labels[0][0]]
    for y, _, _ in labels[1:]:
        ys.append(max(y, ys[-1] + gap))
    for (y_true, x, text), y in zip(labels, ys):
        ax.annotate(text, (x, y_true), xytext=(x, y), textcoords="data", va="center", fontsize=8.5,
                    color=TEXT_SECONDARY, annotation_clip=False,
                    xycoords="data").set_position((x + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.015, y))


def plot_secs_vs_duration(df: pd.DataFrame, baseline: float | None, out: Path) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ladder, other = _condition_groups(df)
    colors = condition_colors(ladder, other)
    panels = [("Noise level (white noise)", ladder)]
    if set(other) - set(ladder):  # only when it adds conditions beyond the SNR ladder
        panels.append(("Recording condition", other))
    panels = [p for p in panels if p[1]]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.9), sharey=True, facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    agg = df.groupby(["condition", "duration_s"])["secs"].mean().reset_index()
    for ax, (title, conds) in zip(axes, panels):
        _style_axes(ax)
        end_labels: list[list] = []
        for c in conds:
            sub = agg[agg.condition == c].sort_values("duration_s")
            color = colors[c]
            ax.plot(sub.duration_s, sub.secs, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=c, solid_capstyle="round")
            if len(conds) <= 4 and len(sub):
                end_labels.append([float(sub.secs.iloc[-1]), float(sub.duration_s.iloc[-1]), c])
        _place_end_labels(ax, end_labels)
        if baseline is not None and not math.isnan(baseline):
            ax.axhline(baseline, color=BASELINE, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate("real vs real", (ax.get_xlim()[0], baseline), xytext=(4, 4), textcoords="offset points",
                        fontsize=8, color=TEXT_SECONDARY)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Reference recording length (s)")
        durations = sorted(df.duration_s.unique())
        ax.set_xticks(durations)
        ax.set_xticklabels([f"{d:g}" for d in durations])
        # Legend below the plot so it never collides with lines or direct labels.
        ax.legend(frameon=False, fontsize=8.5, labelcolor=TEXT_SECONDARY, loc="upper center",
                  bbox_to_anchor=(0.5, -0.17), ncol=min(len(conds), 4), handlelength=1.6)
        if len(conds) <= 4:
            ax.set_xlim(right=max(durations) * 1.22)
    axes[0].set_ylabel("Speaker similarity (SECS, cosine)")
    fig.suptitle("Voice similarity vs. reference length", x=0.01, ha="left", fontsize=13, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_condition_summary(df: pd.DataFrame, order: list[str], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("secs", "Speaker similarity (SECS) ↑"), ("wer", "Word error rate ↓"), ("utmos", "Naturalness (UTMOS) ↑")]
    metrics = [m for m in metrics if df[m[0]].notna().any()]
    agg = df.groupby("condition")[[m[0] for m in metrics]].mean().reindex([c for c in order if c in set(df.condition)])
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 0.45 * len(agg) + 1.6), sharey=True,
                             facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    y = np.arange(len(agg))
    for ax, (col, title) in zip(axes, metrics):
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        vals = agg[col].values
        ax.barh(y, vals, height=0.62, color=CATEGORICAL[0], edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            if not math.isnan(v):
                ax.annotate(f"{v:.2f}", (v, yi), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=8, color=TEXT_SECONDARY)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlim(0, np.nanmax(vals) * 1.2 if np.isfinite(np.nanmax(vals)) and np.nanmax(vals) > 0 else 1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(agg.index)
    axes[0].invert_yaxis()
    fig.suptitle("Effect of recording condition (mean over all durations and speakers)", x=0.01, ha="left",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------------- listening test
def make_listening_test(df: pd.DataFrame, out_dir: Path, per_speaker: int = 6, seed: int = 0) -> Path | None:
    have = df[df.audio_path.fillna("") != ""]
    if have.empty:
        return None
    picks = []
    for _, g in have.groupby("speaker"):
        picks.append(g.sample(n=min(per_speaker, len(g)), random_state=seed))
    sel = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    sel["blind_id"] = [f"S{i + 1:03d}" for i in range(len(sel))]
    sheet = sel[["blind_id", "audio_path", "text"]].copy()
    sheet["naturalness_1to5"] = ""
    sheet["similarity_to_speaker_1to5"] = ""
    sheet.to_csv(out_dir / "listening_test.csv", index=False)
    sel[["blind_id", "key", "speaker", "model", "condition", "duration_s"]].to_csv(
        out_dir / "listening_test_key.csv", index=False
    )
    return out_dir / "listening_test.csv"


# ------------------------------------------------------------------------------------- report
def build_report(out_dir: str | Path, listening_per_speaker: int = 6) -> Path:
    out_dir = Path(out_dir)
    df = pd.read_csv(out_dir / "results.csv")
    for c in ("secs", "wer", "cer", "utmos", "ref_snr_est_db", "rtf", "snr_target_db"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    base = pd.read_csv(out_dir / "baseline.csv") if (out_dir / "baseline.csv").is_file() else pd.DataFrame()
    zs = df[df.model == "pretrained"]
    ladder, other = _condition_groups(zs) if not zs.empty else ([], [])
    order = list(dict.fromkeys(ladder + other))

    baseline_secs = float(base.secs_real_vs_real.mean()) if not base.empty else None
    fig1 = plot_secs_vs_duration(zs, baseline_secs, out_dir / "secs_vs_duration.png") if not zs.empty else None
    fig2 = plot_condition_summary(zs, order, out_dir / "condition_summary.png") if not zs.empty else None
    lt = make_listening_test(df, out_dir, listening_per_speaker)

    # summaries written as CSV too
    summary = (
        zs.groupby(["condition", "duration_s"])[["secs", "wer", "cer", "utmos", "rtf"]].mean().reset_index()
    )
    summary.to_csv(out_dir / "summary_condition_duration.csv", index=False)

    md = [f"# MyVoice AI – experiment report (`{out_dir.name}`)", ""]
    n_spk = df.speaker.nunique()
    md += [
        f"- Generations: **{len(df)}** across **{n_spk}** speakers "
        f"({', '.join(sorted(df.speaker.unique()))})",
        f"- Reference durations: {', '.join(f'{d:g}s' for d in sorted(df.duration_s.unique()))}",
        f"- Conditions: {', '.join(order)}",
        f"- Mean real-time factor: {df.rtf.mean():.2f} (compute seconds per audio second)",
        "",
        "Metrics: **SECS** = cosine similarity of WavLM-SV speaker embeddings between generated speech and "
        "held-out real speech of the same speaker (higher = more similar). **WER** = Whisper word error rate "
        "vs. the input text (lower = more intelligible). **UTMOS** = predicted naturalness MOS, 1–5.",
        "",
    ]
    if not base.empty:
        md += ["## Ground truth (real vs. real speech)", "",
               _md_table(base[["speaker", "gender", "secs_real_vs_real", "utmos_real"]]), "",
               f"Average real-vs-real SECS = **{baseline_secs:.3f}**, the practical ceiling for cloned speech.", ""]
    if fig1:
        md += ["## Voice similarity vs. reference length", "", f"![SECS vs duration]({fig1.name})", ""]
    md += ["### SECS by condition × duration", "", _md_table(_pivot(zs, "secs", order)), ""]
    md += ["### WER by condition × duration", "", _md_table(_pivot(zs, "wer", order)), ""]
    if zs.utmos.notna().any():
        md += ["### UTMOS by condition × duration", "", _md_table(_pivot(zs, "utmos", order)), ""]
    if fig2:
        md += ["## Condition summary", "", f"![Condition summary]({fig2.name})", ""]

    # Findings computed from the data
    md += ["## Key findings (computed)", ""]
    d_agg = zs.groupby("duration_s").secs.mean()
    if len(d_agg) >= 2:
        md.append(
            f"- Averaged over all conditions, going from {d_agg.index.min():g}s to {d_agg.index.max():g}s of reference audio changes "
            f"mean SECS from {d_agg.iloc[0]:.3f} to {d_agg.iloc[-1]:.3f} ({d_agg.iloc[-1] - d_agg.iloc[0]:+.3f})."
        )
        sat = d_agg[d_agg >= d_agg.max() - 0.01]
        md.append(f"- Similarity is within 0.01 of its best from **{sat.index.min():g}s** of reference audio.")
    c_agg = zs.groupby("condition")[["secs", "wer"]].mean()
    if "clean" in c_agg.index:
        for c in c_agg.index:
            if c == "clean":
                continue
            md.append(
                f"- `{c}` vs clean: SECS {c_agg.loc[c, 'secs'] - c_agg.loc['clean', 'secs']:+.3f}, "
                f"WER {c_agg.loc[c, 'wer'] - c_agg.loc['clean', 'wer']:+.3f}"
            )
    den = [c for c in c_agg.index if "denoise" in c]
    for c in den:
        raw = c.replace("_denoised", "")
        if raw in c_agg.index:
            delta = c_agg.loc[c, "secs"] - c_agg.loc[raw, "secs"]
            verdict = "helps" if delta > 0.005 else ("hurts" if delta < -0.005 else "makes little difference")
            md.append(f"- Noise reduction on `{raw}` {verdict} similarity (ΔSECS {delta:+.3f}).")
    valid = zs[["ref_snr_est_db", "secs"]].dropna()
    if len(valid) > 5:
        rho = valid.ref_snr_est_db.rank().corr(valid.secs.rank())
        md.append(f"- Spearman ρ between estimated reference SNR and SECS: **{rho:.2f}**.")
    md.append("")

    by_src = zs.groupby("source")[["secs", "wer", "utmos"]].mean().reset_index()
    if len(by_src) > 1:
        md += ["## Public dataset vs. own recordings", "", _md_table(by_src), ""]

    ft = df[df.model != "pretrained"]
    if not ft.empty:
        md += ["## Zero-shot vs. fine-tuned", ""]
        spk = ft.speaker.unique()
        cmp_ = df[df.speaker.isin(spk) & df.condition.isin(ft.condition.unique())]
        tab = cmp_.groupby(["speaker", "model", "condition"])[["secs", "wer", "utmos"]].mean().reset_index()
        md += [_md_table(tab), ""]

    md += ["## Per-speaker results", "",
           _md_table(zs.groupby(["speaker", "gender"])[["secs", "wer", "utmos"]].mean().reset_index()), ""]
    if lt:
        md += ["## Human listening test", "",
               f"`{lt.name}` lists blinded samples to rate 1–5 for naturalness and similarity. "
               "`listening_test_key.csv` maps blind ids back to conditions.", ""]
    report = out_dir / "report.md"
    report.write_text("\n".join(md), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--listening-per-speaker", type=int, default=6)
    a = p.parse_args(argv)
    print(build_report(a.out_dir, a.listening_per_speaker))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
