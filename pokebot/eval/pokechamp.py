"""
Loading the PokeBot vs PokéChamp results (scripts/vs_pokechamp.py's JSONL files).

Each results/pokechamp/<agent>.jsonl line is one battle seen from our side:
    {"agent", "checkpoint", "mode", "our_team", "opp_team",
     "result": "win" | "loss" | "tie" | "timeout" | "error", "turns",
     "our_ms_per_decision", "pokechamp_ms_per_decision", "pokechamp_settings",
     "model", "gpu", "timestamp"}

Timeouts and errors are counted but left out of the win rate. PokéChamp's own
per-battle details (latency spread, LLM calls) are in results/pokechamp/serve/,
which this loader doesn't read.
"""

import json
import math
from collections import Counter
from pathlib import Path

#Constants
RESULTS = ("win", "loss", "tie", "timeout", "error")


#Stats
def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a win rate (same as scripts/bc_play.py's); (0, 1) when n is 0."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _mean(values: list) -> float | None:
    """Mean of the values that aren't None, or None if there are none."""
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _one_value(values: list) -> str | None:
    """The value all lines share, or the distinct values joined with ", " if they differ."""
    distinct = sorted({str(v) for v in values if v is not None})
    return ", ".join(distinct) if distinct else None


#Loading
def read_lines(path: Path) -> list[dict]:
    """The JSON objects in one JSONL file, skipping blank lines; a bad line raises with its line number."""
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{number}: not valid JSON ({e})") from e
        if record.get("result") not in RESULTS:
            raise ValueError(f"{path}:{number}: result {record.get('result')!r} is not one of {', '.join(RESULTS)}")
        records.append(record)
    return records


def load_pokechamp_results(results_dir: str | Path) -> dict[str, dict]:
    """
    Summarise every *.jsonl file in *results_dir* (not its subfolders), grouped by agent.

    Parameters
    ----------
    results_dir : str or Path
        Folder holding the per-agent JSONL files, e.g. results/pokechamp.

    Returns
    -------
    dict[str, dict]
        For each agent: "wins", "losses", "ties", "battles" (wins + losses +
        ties), "timeouts", "errors", "win_rate" (wins / battles, ties count as
        not won; None with no battles), "ci95" (Wilson interval of win_rate as
        [low, high]), "our_ms" and "pokechamp_ms" (mean of the per-battle ms per
        decision over every line that has one, timeouts and errors included,
        since they cost time too), "model" and "gpu" (the value the lines
        share, or the distinct values joined with ", ").
    """
    by_agent: dict[str, list[dict]] = {}
    for path in sorted(Path(results_dir).glob("*.jsonl")):
        for record in read_lines(path):
            by_agent.setdefault(record["agent"], []).append(record)

    summaries = {}
    for agent, records in sorted(by_agent.items()):
        counts = Counter(r["result"] for r in records)
        battles = counts["win"] + counts["loss"] + counts["tie"]
        low, high = wilson(counts["win"], battles)
        summaries[agent] = {
            "wins": counts["win"],
            "losses": counts["loss"],
            "ties": counts["tie"],
            "battles": battles,
            "timeouts": counts["timeout"],
            "errors": counts["error"],
            "win_rate": counts["win"] / battles if battles else None,
            "ci95": [low, high],
            "our_ms": _mean([r.get("our_ms_per_decision") for r in records]),
            "pokechamp_ms": _mean([r.get("pokechamp_ms_per_decision") for r in records]),
            "model": _one_value([r.get("model") for r in records]),
            "gpu": _one_value([r.get("gpu") for r in records]),
        }
    return summaries
