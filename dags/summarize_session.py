#!/usr/bin/env python
"""
Session summary
Loads control-club (7 Iron) shots for a single practice date from the SQLite
database written by etl.py (table "shots"), along with all control-club shots
from the 30 calendar days before that date, and hands both to
summarize_session() for analysis and plotting. All sessions on the focus date
are combined, regardless of practice_date_index. Other clubs are ignored.

A language model (local Ollama by default, or Anthropic, OpenAI or Google
Gemini) then chooses which facts and charts tell the story, and the
script writes a Quarto document to <summary_directory>/<date>_<run_id>.qmd, which
renders to PowerPoint. The model never writes code: fact sentences come from
report_facts.py, charts from report_charts.py, and the document queries the
database when rendered. Only the model's commentary is free text.

Usage:
    python summarize_session.py              # most recent practice date
    python summarize_session.py 2024-01-15   # all sessions on that date
    python summarize_session.py --provider anthropic   # or openai, gemini, ollama
    python summarize_session.py --no-llm     # print the data table only
    quarto render <summary_directory>/<date>_<run_id>.qmd

Each successful report also adds a line to <summary_directory>/run_log.jsonl
(timing, tokens and model settings). Failed runs are not logged.

API keys for the cloud providers go in dags/.env (see .env_example).
"""

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import create_engine, text

import llm_providers
import report_charts
import report_facts

# ---------------------------------------------------------------------------
# Configuration (same config.yml that etl.py reads)
# ---------------------------------------------------------------------------

DAG_ROOT = Path(__file__).parent
CONFIG_PATH = DAG_ROOT / "config.yml"
SLIDE_TEMPLATE = DAG_ROOT / "report_template.pptx"  # sets the slide fonts
SHOTS_TABLE = "shots"
CONTROL_CLUB = "7 Iron"
BASELINE_DAYS = 30

KEY_COLUMNS = ['ftp','club_path','carry_distance','side_distance','curve_distance','low_point','aoa','launch_v','descent_v','smash','club_speed']

# Suggested 7 Iron windows (inclusive) for a single shot. Adjust to taste.
# Angles are in degrees, distances in yards, low_point in inches.
IDEAL_RANGES = {
    "ftp":            (-2.0, 2.0),
    "club_path":      (-2.0, 2.0),
    "smash":          (1.33, 1.45),
    "aoa":            (-6.0, -2.0),
    "low_point":      (3.0, 5.0),
    "launch_v":       (15.0, 19.0),
    "descent_v":      (43.0, 50.0),
    "side_distance":  (-10.0, 10.0),
    "curve_distance": (-10.0, 10.0),
}
# Metrics with no ideal window, where a higher average counts as progress
HIGHER_IS_BETTER = ["club_speed", "carry_distance"]

# Changes smaller than these are reported as "steady" / "similar"
MIN_RANGE_SHIFT_PTS = 10    # percentage points of shots inside the ideal range
MIN_MEAN_SHIFT_SD = 0.2     # change in mean, in baseline standard deviations
MIN_SPREAD_SHIFT = 0.10     # relative change in standard deviation or IQR
MIN_SKEW_SD = 0.2           # mean-to-median gap, in session standard deviations

with open(CONFIG_PATH) as f:
    cfg = yaml.load(f, yaml.FullLoader)
    DB_NAME = cfg["database_file"]
    LLM_PROVIDER = cfg.get("llm_provider", "ollama")
    # Per-provider overrides of llm_providers.DEFAULT_SETTINGS
    LLM_SETTINGS = cfg.get("llm_settings") or {}
    SUMMARY_DIR = Path(cfg.get("summary_directory", DAG_ROOT.parent / "session_summaries"))


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

def get_engine(db_name: str = DB_NAME):
    return create_engine(f"sqlite:///{db_name}")


def get_latest_date(engine) -> str:
    """Return the most recent practice_date with control-club shots."""
    query = text(
        f"SELECT MAX(practice_date) FROM {SHOTS_TABLE} WHERE club = :club"
    )
    with engine.connect() as conn:
        row = conn.execute(query, {"club": CONTROL_CLUB}).fetchone()
    if row is None or row[0] is None:
        raise RuntimeError(f"No '{CONTROL_CLUB}' shots found in table '{SHOTS_TABLE}'.")
    return row[0]


def load_session(engine, practice_date: str) -> pd.DataFrame:
    """Load control-club shots for a date, across all session indexes."""
    query = (
        f"SELECT * FROM {SHOTS_TABLE} "
        "WHERE practice_date = :date AND club = :club "
        "ORDER BY practice_date_index, shot_index"
    )
    params = {"date": practice_date, "club": CONTROL_CLUB}
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


def load_baseline(engine, practice_date: str) -> pd.DataFrame:
    """Load control-club shots from the BASELINE_DAYS calendar days before a date.

    Window is exclusive on both ends:
        practice_date - BASELINE_DAYS < practice_date_of_shot < practice_date
    Assumes practice_date is stored as ISO 'YYYY-MM-DD' text.
    """
    query = (
        f"SELECT * FROM {SHOTS_TABLE} "
        "WHERE club = :club "
        "AND practice_date < :date "
        "AND practice_date > date(:date, :offset) "
        "ORDER BY practice_date, practice_date_index, shot_index"
    )
    params = {
        "club": CONTROL_CLUB,
        "date": practice_date,
        "offset": f"-{BASELINE_DAYS} days",
    }
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


# ---------------------------------------------------------------------------
# Summary (to be filled in)
# ---------------------------------------------------------------------------

def summarize_session(session: pd.DataFrame, baseline: pd.DataFrame) -> None:
    """Compare the focus date's shots to the prior-30-day baseline.

    TODO: define graphs.
    """

    PERCENTILES = [25, 50, 75]

    session_aggs = pd.DataFrame([
        {
            f'{col}_{p}': session[col].quantile(p / 100) 
            for col in KEY_COLUMNS for p in PERCENTILES
        } |
        {
            f'{col}_mean': session[col].mean()
            for col in KEY_COLUMNS 
        } |
        {
            f'{col}_stdev': session[col].std()
            for col in KEY_COLUMNS 
        }
    ])
    baseline_aggs = pd.DataFrame([
        {
            f'{col}_{p}': baseline[col].quantile(p / 100) 
            for col in KEY_COLUMNS for p in PERCENTILES
        } |
        {
            f'{col}_mean': baseline[col].mean()
            for col in KEY_COLUMNS 
        } |
        {
            f'{col}_stdev': baseline[col].std()
            for col in KEY_COLUMNS 
        }
    ])

    return (session_aggs, baseline_aggs)


# ---------------------------------------------------------------------------
# Scorecard: every number and verdict the story is allowed to rely on
# ---------------------------------------------------------------------------

def pct_in_range(values: pd.Series, low: float, high: float) -> float:
    """Percent of non-missing shots inside [low, high]."""
    values = values.dropna()
    return values.between(low, high).mean() * 100 if len(values) else float("nan")


def verdict(change: float, threshold: float, up: str, down: str, flat: str | None) -> str | None:
    """Name the direction of a change, ignoring changes below the threshold."""
    if pd.isna(change):
        return "no data" if flat else None
    if change >= threshold:
        return up
    if change <= -threshold:
        return down
    return flat


def build_scorecard(
    session: pd.DataFrame,
    baseline: pd.DataFrame,
    session_aggs: pd.DataFrame,
    baseline_aggs: pd.DataFrame,
) -> pd.DataFrame:
    """One row per metric: mean, percentiles, spread, ideal-range hit rate and verdicts.

    Percentiles and means describe all baseline shots. Both spread measures
    (standard deviation and interquartile range) compare the session to a typical
    (median) baseline day, so day-to-day drift doesn't flatter the session.
    """
    daily = baseline.groupby("practice_date")[KEY_COLUMNS]
    daily_stdev = daily.std().median()
    # A day with a single shot has no meaningful spread, so leave it out
    daily_iqr = (daily.quantile(0.75) - daily.quantile(0.25)).where(daily.count() > 1).median()

    rows = []
    for col in KEY_COLUMNS:
        base_mean = baseline_aggs[f"{col}_mean"].iloc[0]
        sess_mean = session_aggs[f"{col}_mean"].iloc[0]
        sess_stdev = session_aggs[f"{col}_stdev"].iloc[0]
        sess_iqr = session_aggs[f"{col}_75"].iloc[0] - session_aggs[f"{col}_25"].iloc[0]
        row = {
            "metric": col,
            "base_mean": base_mean,
            "session_mean": sess_mean,
            "base_p25": baseline_aggs[f"{col}_25"].iloc[0],
            "base_median": baseline_aggs[f"{col}_50"].iloc[0],
            "base_p75": baseline_aggs[f"{col}_75"].iloc[0],
            "session_p25": session_aggs[f"{col}_25"].iloc[0],
            "session_median": session_aggs[f"{col}_50"].iloc[0],
            "session_p75": session_aggs[f"{col}_75"].iloc[0],
            "mean_skew": verdict(
                (sess_mean - session_aggs[f"{col}_50"].iloc[0]) / sess_stdev,
                MIN_SKEW_SD, "above", "below", None,
            ),
            "base_stdev": daily_stdev[col],
            "session_stdev": sess_stdev,
            # Sign is flipped because a smaller spread is the better outcome
            "stdev_verdict": verdict(
                1 - sess_stdev / daily_stdev[col], MIN_SPREAD_SHIFT,
                "tighter", "looser", "similar",
            ),
            "base_iqr": daily_iqr[col],
            "session_iqr": sess_iqr,
            "iqr_verdict": verdict(
                1 - sess_iqr / daily_iqr[col], MIN_SPREAD_SHIFT,
                "tighter", "looser", "similar",
            ),
        }

        if col in IDEAL_RANGES:
            low, high = IDEAL_RANGES[col]
            base_pct = pct_in_range(baseline[col], low, high)
            sess_pct = pct_in_range(session[col], low, high)
            row |= {
                "ideal_range": f"{low:g} to {high:g}",
                "base_pct_in_range": base_pct,
                "session_pct_in_range": sess_pct,
                "progress": verdict(
                    sess_pct - base_pct, MIN_RANGE_SHIFT_PTS,
                    "improved", "regressed", "steady",
                ),
            }
        elif col in HIGHER_IS_BETTER:
            shift = (sess_mean - base_mean) / baseline_aggs[f"{col}_stdev"].iloc[0]
            row["progress"] = verdict(
                shift, MIN_MEAN_SHIFT_SD, "improved", "regressed", "steady"
            )
        rows.append(row)

    columns = [
        "metric", "base_mean", "session_mean",
        "base_p25", "base_median", "base_p75",
        "session_p25", "session_median", "session_p75",
        "base_stdev", "session_stdev", "stdev_verdict",
        "base_iqr", "session_iqr", "iqr_verdict",
        "ideal_range", "base_pct_in_range", "session_pct_in_range", "progress",
        "mean_skew",
    ]
    return pd.DataFrame(rows, columns=columns).set_index("metric").round(2)


# ---------------------------------------------------------------------------
# Narrative: the LLM picks facts and charts and adds short commentary
# ---------------------------------------------------------------------------

# Letters, numbers and ordinary punctuation only. This blocks the characters that
# could start code, shortcodes, HTML or math inside Quarto.
PLAIN_TEXT = re.compile(r"""[A-Za-z0-9][A-Za-z0-9 _%°+,.;:'’"()?!/&\-–—]*""")


def report_schema(fact_ids: list[str], chart_ids: list[str]) -> type[BaseModel]:
    """The only shape of reply accepted from the model."""
    FactId = Literal[tuple(fact_ids)]
    ChartId = Literal[tuple(chart_ids)]

    class Point(BaseModel):
        model_config = ConfigDict(extra="forbid")
        # Both limits keep the text on one slide
        fact_ids: list[FactId] = Field(min_length=1, max_length=2)
        commentary: str = Field(min_length=1, max_length=220)
        chart: ChartId | None

        @field_validator("commentary")
        @classmethod
        def plain_text(cls, value: str) -> str:
            value = value.strip()
            if not PLAIN_TEXT.fullmatch(value):
                bad = sorted({c for c in value if not PLAIN_TEXT.fullmatch("a" + c)})
                raise ValueError(f"commentary must be one line of plain words; remove {bad}")
            return value

    class Report(BaseModel):
        model_config = ConfigDict(extra="forbid")
        summary: Point
        key_points: list[Point] = Field(min_length=3, max_length=5)
        recommendations: list[Point] = Field(min_length=2, max_length=3)

    return Report


# Kept terse on purpose: the local model's context window is limited
STORY_INSTRUCTIONS = """\
Golf coach: review a right-handed golfer's 7 Iron session against the previous {days} days. Pick facts and charts by ID and comment.
JSON only: {{"summary":P,"key_points":[3-5 P],"recommendations":[2-3 P]}}
P={{"fact_ids":[1-2 IDs],"commentary":str,"chart":ID or null}}
summary: overall swing quality. key_points: strengths and weaknesses, linking metrics. recommendations: practice priorities from weaknesses.
commentary: interpret the chosen facts, max 220 characters, plain text, ordinary metric names. No unsupported claims or causes. Never contradict verdicts (steady/similar = unchanged).
Key skills: strike (smash) and direction (ftp, club_path, side, curve). Carry consistency matters. Speed trades off against strike and direction; mention only if worthwhile.
Open ftp curves right (fade/slice), closed left (draw/hook); a right miss is never a pull. club_path is swing direction, not face. median = typical shot; iqr, stdev = spread.
"""


def llm_settings(provider: str) -> dict:
    """The provider's default settings, updated with any from config.yml."""
    return llm_providers.DEFAULT_SETTINGS[provider] | LLM_SETTINGS.get(provider, {})


def write_story(
    scorecard: pd.DataFrame, n_session: int, n_baseline: int, provider: str
) -> tuple[BaseModel, list[dict], str]:
    """Ask the provider's model for a report, retrying once if it is rejected.

    Returns the report, one log entry per attempt and the model that answered.
    """
    ask = llm_providers.PROVIDERS[provider]
    settings = llm_settings(provider)
    facts = report_facts.fact_catalog(scorecard)
    schema = report_schema(list(facts), report_charts.chart_ids(KEY_COLUMNS))
    data = (
        f"Shots: session={n_session}, previous {BASELINE_DAYS} days={n_baseline}\n\n"
        f"Facts:\n{report_facts.compact_facts(scorecard)}\n\n"
        f"Charts: {report_charts.CHART_HELP}"
    )
    system = STORY_INSTRUCTIONS.format(days=BASELINE_DAYS)
    messages = [{"role": "user", "content": data}]
    attempts = []
    for attempt in (1, 2):
        started = time.perf_counter()
        response = ask(system, messages, schema, **settings)
        attempts.append({
            "seconds": round(time.perf_counter() - started, 2),
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "accepted": False,
            "rejection": None,
        })
        reply = response.text.strip()
        print(f"Attempt {attempt}: {response.input_tokens} input tokens, {response.output_tokens} output tokens.")
        # Tolerate a reply wrapped in a Markdown code fence
        reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", reply)
        try:
            report = schema.model_validate_json(reply)
            attempts[-1]["accepted"] = True
            return report, attempts, response.model
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['msg'][:200]}" for err in e.errors()[:5]
            )
            print(f"Attempt {attempt} rejected: {problems}")
            attempts[-1]["rejection"] = problems
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"That reply was rejected: {problems}. Send the corrected JSON only."},
            ]
    raise SystemExit(f"{provider} model '{settings['model']}' did not return a valid report; nothing was written.")


# ---------------------------------------------------------------------------
# Quarto document (written entirely by this script)
# ---------------------------------------------------------------------------

QMD_HEADER = """\
---
title: "{club} session: {date}"
format:
  pptx:
    reference-doc: {template!r}
execute:
  echo: false
  warning: false
jupyter: python3
---

```{{python}}
# Setup: load shots from the database
import sys
sys.path.insert(0, {dag_root!r})
import report_charts
import report_facts
import summarize_session as s

engine = s.get_engine()
session = s.load_session(engine, {date!r})
baseline = s.load_baseline(engine, {date!r})
scorecard = s.build_scorecard(session, baseline, *s.summarize_session(session, baseline))
facts = report_facts.fact_catalog(scorecard)
tables = s.supporting_tables(scorecard)
```
"""


def python_cell(code: str, *options: str) -> str:
    return "\n".join(["```{python}", *(f"#| {o}" for o in options), code, "```"]) + "\n"


def chart_cell(chart_id: str) -> str:
    return python_cell(f'report_charts.draw("{chart_id}", session, baseline, s.IDEAL_RANGES)')


def point_slide(title: str, point: BaseModel, chart_id: str | None) -> str:
    """One slide: facts and commentary, with the chart (if any) in a second column."""
    ids = ", ".join(f'"{i}"' for i in point.fact_ids)
    text = (
        python_cell(f"report_facts.show(facts, {ids})", "output: asis")
        + f"\n**Model interpretation:** *{point.commentary}*\n"
    )
    if not chart_id:
        return f"## {title}\n\n{text}"
    return (
        f"## {title}\n\n"
        ":::: {.columns}\n\n"
        f'::: {{.column width="45%"}}\n{text}:::\n\n'
        f'::: {{.column width="55%"}}\n{chart_cell(chart_id)}:::\n\n'
        "::::\n"
    )


def build_qmd(date: str, report: BaseModel) -> str:
    """Assemble the Quarto document from the model's validated choices."""
    parts = [QMD_HEADER.format(club=CONTROL_CLUB, date=date, dag_root=str(DAG_ROOT.resolve()),
                              template=str(SLIDE_TEMPLATE.resolve()))]
    drawn = set()  # each chart appears once, next to the first point that asks for it
    sections = [
        ("Summary", [report.summary]),
        ("Key Points", report.key_points),
        ("Recommendations", report.recommendations),
    ]
    for heading, points in sections:
        for number, point in enumerate(points, start=1):
            title = heading if len(points) == 1 else f"{heading} ({number} of {len(points)})"
            chart_id = point.chart if point.chart not in drawn else None
            drawn.add(point.chart)
            parts.append(point_slide(title, point, chart_id))

    # The appendix is the same in every report; the model has no say in it
    parts.append("## Appendix: data included\n")
    parts.append(python_cell(
        'print(f"{len(session):,} shots this session, compared with {len(baseline):,} "\n'
        '      f"from the previous {s.BASELINE_DAYS} days.")',
        "output: asis",
    ))
    for title in ("Typical shot", "Targets", "Middle half", "Standard deviation"):
        parts.append(f"## Appendix: {title.lower()}\n")
        parts.append(python_cell(f'print(tables["{title}"])', "output: asis"))
    for chart_id, title in (
        ("in_range", "shots in ideal range"),
        ("path_vs_face", "direction control"),
        ("dispersion", "shot pattern"),
    ):
        parts.append(f"## Appendix: {title}\n")
        parts.append(chart_cell(chart_id))
    parts.append("## Appendix: distributions\n")
    parts.append(python_cell(
        "report_charts.distribution_grid(session, baseline, s.KEY_COLUMNS, s.IDEAL_RANGES)"
    ))
    return "\n".join(parts)


def to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame (including its index) as a Markdown table."""
    df = df.reset_index()
    lines = [list(df.columns), ["---"] * len(df.columns)]
    lines += [
        ["-" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v) for v in row]
        for row in df.itertuples(index=False)
    ]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def supporting_tables(scorecard: pd.DataFrame) -> dict[str, str]:
    """The scorecard as titled Markdown tables, narrow enough for a slide."""
    card = scorecard.copy()
    for period in ("base", "session"):
        card[f"{period}_middle_half"] = [
            "-" if pd.isna(low) else f"{low:g} to {high:g}"
            for low, high in zip(card[f"{period}_p25"], card[f"{period}_p75"])
        ]
    for column in ("base_pct_in_range", "session_pct_in_range"):
        card[column] = card[column].round(0)
    # "Prev" is the previous 30 days; "now" is this session
    tables = {
        "Typical shot": {
            "base_median": "Median prev", "session_median": "Median now",
            "base_mean": "Mean prev", "session_mean": "Mean now",
        },
        "Targets": {
            "ideal_range": "Ideal range", "base_pct_in_range": "% in prev",
            "session_pct_in_range": "% in now", "progress": "Progress",
        },
        "Middle half": {
            "base_middle_half": "Prev", "session_middle_half": "Now",
            "base_iqr": "IQR typical day", "session_iqr": "IQR now", "iqr_verdict": "Verdict",
        },
        "Standard deviation": {
            "base_stdev": "Typical day", "session_stdev": "Now", "stdev_verdict": "Verdict",
        },
    }
    card.index = pd.Index([report_facts.LABELS[m][0] for m in card.index], name="Metric")
    return {
        title: to_markdown_table(card[list(columns)].rename(columns=columns))
        for title, columns in tables.items()
    }


# ---------------------------------------------------------------------------
# Run log: one record per successful report, for comparing providers
# ---------------------------------------------------------------------------

def baseline_range(target_date: str) -> tuple[str, str]:
    """First and last calendar days that load_baseline() includes."""
    target = dt.date.fromisoformat(target_date)
    first = target - dt.timedelta(days=BASELINE_DAYS - 1)
    last = target - dt.timedelta(days=1)
    return first.isoformat(), last.isoformat()


def append_run_log(record: dict) -> Path:
    """Add one run to the log, one JSON object per line."""
    log_path = SUMMARY_DIR / "run_log.jsonl"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return log_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Summarize a practice date ({CONTROL_CLUB} only) against the prior {BASELINE_DAYS} days."
    )
    parser.add_argument("date", nargs="?", help="Practice date (YYYY-MM-DD). Defaults to latest date.")
    parser.add_argument("--provider", choices=llm_providers.PROVIDERS, default=LLM_PROVIDER,
                        help="Which LLM writes the report (default: %(default)s).")
    parser.add_argument("--no-llm", action="store_true", help="Print the data table without calling an LLM.")
    args = parser.parse_args()
    # argparse doesn't check the default, which comes from config.yml
    if args.provider not in llm_providers.PROVIDERS:
        parser.error(f"unknown llm_provider '{args.provider}' in config.yml")
    load_dotenv(DAG_ROOT / ".env")
    started = time.perf_counter()
    run_id = f"{dt.datetime.now():%Y%m%dT%H%M%S}-{args.provider}"

    engine = get_engine()
    date = args.date or get_latest_date(engine)

    session = load_session(engine, date)
    if session.empty:
        raise SystemExit(f"No {CONTROL_CLUB} shots found for {date}.")

    baseline = load_baseline(engine, date)
    if baseline.empty:
        raise SystemExit(f"No {CONTROL_CLUB} shots in the {BASELINE_DAYS} days before {date}; nothing to compare.")

    print(f"Loaded {len(session):,} {CONTROL_CLUB} shots for {date}.")
    print(f"Loaded {len(baseline):,} baseline shots from the {BASELINE_DAYS} days prior.")
    session_aggs, baseline_aggs = summarize_session(session, baseline)
    scorecard = build_scorecard(session, baseline, session_aggs, baseline_aggs)
    if args.no_llm:
        for title, table in supporting_tables(scorecard).items():
            print(f"\n### {title}\n\n{table}")
        return

    model = llm_settings(args.provider)["model"]
    print(f"Writing the report with {args.provider} ({model}); this can take several minutes...")
    try:
        story, attempts, model_served = write_story(
            scorecard, len(session), len(baseline), args.provider
        )
    except llm_providers.LLMError as e:
        raise SystemExit(f"{args.provider} request failed (model '{model}'): {e}")

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    report_path = SUMMARY_DIR / f"{date}_{run_id}.qmd"
    report_path.write_text(build_qmd(date, story), encoding="utf-8")
    print(f"Saved to {report_path}")

    baseline_start, baseline_end = baseline_range(date)
    settings = llm_settings(args.provider) | llm_providers.FIXED_SETTINGS[args.provider]
    log_path = append_run_log({
        "run_id": run_id,
        "target_date": date,
        "baseline_start": baseline_start,
        "baseline_end": baseline_end,
        "provider": args.provider,
        "model_requested": settings.pop("model"),
        "model_served": model_served,
        "settings": settings,
        "total_seconds": round(time.perf_counter() - started, 2),
        "attempts": attempts,
        "output_file": report_path.name,
    })
    print(f"Logged to {log_path}")
    print(f"Render with: QUARTO_PYTHON={sys.executable} quarto render {report_path}")



if __name__ == "__main__":
    main()
