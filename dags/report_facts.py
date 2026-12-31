"""
Fact sentences for the session report.

Every fact sentence in the report is written here, from the scorecard built by
summarize_session.build_scorecard(). The language model only chooses facts by ID;
it never writes or edits them.
"""

import pandas as pd

# metric: (name, unit, (word for positive values, word for negative values) or None)
LABELS = {
    "ftp":            ("face-to-path", "°", ("open", "closed")),
    "club_path":      ("club path", "°", ("in-to-out", "out-to-in")),
    "carry_distance": ("carry distance", " yds", None),
    "side_distance":  ("side distance", " yds", ("right", "left")),
    "curve_distance": ("curve distance", " yds", ("right", "left")),
    "low_point":      ("low point", " in", ("ahead of the ball", "behind the ball")),
    "aoa":            ("attack angle", "°", None),
    "launch_v":       ("launch angle", "°", None),
    "descent_v":      ("descent angle", "°", None),
    "smash":          ("smash factor", "", None),
    "club_speed":     ("club speed", " mph", None),
}


def value(metric: str, x: float) -> str:
    """A shot value with its unit and, for signed metrics, its direction in words."""
    _, unit, words = LABELS[metric]
    if words is None or x == 0:
        return f"{x:g}{unit}"
    return f"{abs(x):g}{unit} {words[0] if x > 0 else words[1]}"


def width(metric: str, x: float) -> str:
    """A spread (always positive, so it has no direction)."""
    return f"{x:g}{LABELS[metric][1]}"


def ideal_text(metric: str, ideal_range: str) -> str:
    low, high = (float(v) for v in ideal_range.split(" to "))
    _, unit, words = LABELS[metric]
    if low == -high:
        return f"within {high:g}{unit} either side of zero"
    suffix = f" {words[0]}" if words and low > 0 else ""
    return f"between {low:g} and {high:g}{unit}{suffix}"


def fact_catalog(scorecard: pd.DataFrame) -> dict[str, str]:
    """Map fact IDs such as 'low_point.in_range' to finished sentences."""
    facts = {}
    for m, r in scorecard.iterrows():
        name, _, words = LABELS[m]
        title = name[0].upper() + name[1:]

        def known(*columns: str) -> bool:
            return all(pd.notna(r[c]) for c in columns)

        if known("base_median", "session_median"):
            facts[f"{m}.median"] = (
                f"Median {name}: {value(m, r.base_median)} previously, "
                f"{value(m, r.session_median)} this session."
            )
        if known("base_mean", "session_mean"):
            text = (
                f"Average {name}: {value(m, r.base_mean)} previously, "
                f"{value(m, r.session_mean)} this session."
            )
            if pd.notna(r.mean_skew):
                if words:
                    direction = words[0] if r.mean_skew == "above" else words[1]
                    text += f" This session's average sits noticeably further {direction} than its median."
                else:
                    direction = "higher" if r.mean_skew == "above" else "lower"
                    text += f" This session's average is noticeably {direction} than its median."
            # Metrics without an ideal range are judged on their average
            if pd.isna(r.ideal_range) and pd.notna(r.progress):
                text += f" Progress: {r.progress}."
            facts[f"{m}.mean"] = text
        if known("base_p25", "base_p75", "session_p25", "session_p75"):
            facts[f"{m}.middle_half"] = (
                f"Middle half of {name} shots: {value(m, r.session_p25)} to {value(m, r.session_p75)} "
                f"this session; previously {value(m, r.base_p25)} to {value(m, r.base_p75)}."
            )
        for key, label, column, verdict in (
            ("iqr", "interquartile range", "iqr", "iqr_verdict"),
            ("stdev", "standard deviation", "stdev", "stdev_verdict"),
        ):
            if known(f"base_{column}", f"session_{column}"):
                facts[f"{m}.{key}"] = (
                    f"{title} {label}: {width(m, r[f'session_{column}'])} this session against "
                    f"{width(m, r[f'base_{column}'])} on a typical day ({r[verdict]})."
                )
        if known("ideal_range", "base_pct_in_range", "session_pct_in_range"):
            facts[f"{m}.in_range"] = (
                f"{title} shots {ideal_text(m, r.ideal_range)}: {r.base_pct_in_range:.0f}% previously, "
                f"{r.session_pct_in_range:.0f}% this session ({r.progress})."
            )
    return facts


# Units and sign conventions, as briefly as the model needs them
COMPACT_UNITS = {
    "ftp": "deg, +open", "club_path": "deg, +in-to-out", "carry_distance": "yds",
    "side_distance": "yds, +right", "curve_distance": "yds, +right",
    "low_point": "in, +ahead of ball", "aoa": "deg attack angle", "launch_v": "deg launch",
    "descent_v": "deg descent", "smash": "smash factor", "club_speed": "mph",
}


def compact_facts(scorecard: pd.DataFrame) -> str:
    """The facts as one terse line per metric: what the model reads.

    Slides show the sentences from fact_catalog(); this lists the same IDs
    (metric.stat) in far fewer tokens.
    """
    available = fact_catalog(scorecard)
    lines = ["ID=metric.stat. Values prev>now. iqr,stdev prev = typical day."]
    for m, r in scorecard.iterrows():
        mean = f"mean {r.base_mean:g}>{r.session_mean:g}"
        if pd.notna(r.mean_skew):
            mean += f" ({r.mean_skew} median)"
        if pd.isna(r.ideal_range) and pd.notna(r.progress):
            mean += f" {r.progress}"
        stats = {
            "median": f"median {r.base_median:g}>{r.session_median:g}",
            "mean": mean,
            "middle_half": (f"middle_half {r.base_p25:g}..{r.base_p75:g}>"
                            f"{r.session_p25:g}..{r.session_p75:g}"),
            "iqr": f"iqr {r.base_iqr:g}>{r.session_iqr:g} {r.iqr_verdict}",
            "stdev": f"stdev {r.base_stdev:g}>{r.session_stdev:g} {r.stdev_verdict}",
            "in_range": (f"in_range({r.ideal_range}) {r.base_pct_in_range:.0f}%>"
                         f"{r.session_pct_in_range:.0f}% {r.progress}"),
        }
        parts = [text for stat, text in stats.items() if f"{m}.{stat}" in available]
        lines.append(f"{m} [{COMPACT_UNITS[m]}]: " + "; ".join(parts))
    return "\n".join(lines)


def show(facts: dict[str, str], *fact_ids: str) -> None:
    """Print facts as a Markdown list (for Quarto cells with output: asis)."""
    print("\n" + "\n".join(f"- {facts[i]}" for i in fact_ids) + "\n")
