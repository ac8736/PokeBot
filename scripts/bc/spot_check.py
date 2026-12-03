"""
Print battles with their extracted decisions in place, to check by eye.

For each battle and side it prints the log's key lines (turns, both sides'
moves and switches, Tera, faints, can't-move) and, at the point each snapshot
was taken, the decision extracted there:

    >>> turn 3 move: Earthquake   (legal: Earthquake, Protect, ...)

Check that every decision matches what the log shows the player doing next,
and that nothing the player chose is missing.

With --verify it prints nothing per battle and instead checks every label
against the log automatically: a move label has to name the next move this
side used (Tera only if it Terastallized first), a switch label the Pokémon
that came in next.

Run from the repo root with the venv active:
    python scripts/bc/spot_check.py                    # 3 random val battles
    python scripts/bc/spot_check.py --n 10 --seed 4
    python scripts/bc/spot_check.py --battle-id 2213177066-2024-09-30 --role p1
    python scripts/bc/spot_check.py --verify --n 2000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from poke_env.data import to_id_str

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.bc.extract import extract_side  # noqa: E402
from pokebot.bc.replay import (  # noqa: E402
    ROLES,
    battle_skip_reason,
    clean_log,
    collect_team_info,
    read_info,
    side_skip_reason,
)

#Constants
SHOWN_EVENTS = {"turn", "move", "switch", "drag", "-terastallize", "faint", "cant", "win", "upkeep"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show extracted decisions next to the log.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gen9ou")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=3, help="random battles to show (default: 3)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--battle-id", help="show this battle instead of random ones")
    parser.add_argument("--role", choices=ROLES, help="only this side (default: both)")
    parser.add_argument("--verify", action="store_true",
                        help="check every label against the log instead of printing battles")
    return parser.parse_args()


def load(args) -> pl.DataFrame:
    frame = pl.scan_parquet(str(args.data / args.split / "*.parquet")).select("battle_id", "text")
    if args.battle_id:
        return frame.filter(pl.col("battle_id") == args.battle_id).collect()
    total = frame.select(pl.len()).collect().item()
    rows = np.random.default_rng(args.seed).choice(total, size=min(args.n, total), replace=False)
    return frame.with_row_index().filter(pl.col("index").is_in(rows.tolist())).collect()


def show_side(events, info, role):
    result = extract_side(events, info, role, collect_team_info(events, role), describe=True)
    by_index = {}
    for example in result.examples:
        by_index.setdefault(example.index, []).append(example)

    print(f"\n=== {info.battle_id} as {role} ({info.players[role]}, "
          f"{'won' if info.winner == role else 'lost'}) ===")
    for index, event in enumerate(events):
        for example in by_index.get(index, []):
            print(f"    >>> turn {example.turn} {example.kind}: {example.note}")
        if event[1] in SHOWN_EVENTS:
            mark = "*" if len(event) > 2 and event[2].startswith(role) else " "
            print(f"  {mark} |{'|'.join(event[1:])[:110]}")
    skips = {k: v for k, v in result.skips.items() if v}
    print(f"--- {len(result.examples)} decisions, skipped: {skips or 'none'}")


def verify_side(events, info, role) -> tuple[int, list[str]]:
    """Check each label against the next matching log line. Returns (checked, problems)."""
    result = extract_side(events, info, role, collect_team_info(events, role), describe=True)
    problems = []
    for example in result.examples:
        chosen = example.note.split("   (legal")[0]
        later = [(i, e) for i, e in enumerate(events) if i >= example.index and len(e) > 2
                 and e[2].startswith(role)]
        if example.kind in ("move", "tera"):
            moves = [(i, e) for i, e in later if e[1] == "move" and not any(p.startswith("[from]") for p in e[4:])]
            if not moves:
                problems.append(f"turn {example.turn}: no later move for {chosen}")
                continue
            i, move = moves[0]
            tera = any(e[1] == "-terastallize" for j, e in later if j < i)
            if to_id_str(chosen.removesuffix(" + Tera")) != to_id_str(move[3]):
                problems.append(f"turn {example.turn}: label {chosen}, log |move|{move[3]}")
            elif (example.kind == "tera") != tera or chosen.endswith(" + Tera") != tera:
                problems.append(f"turn {example.turn}: label {chosen}, log Tera {tera}")
        else:
            switches = [e for _, e in later if e[1] == "switch"]
            name = chosen.removeprefix("Switch -> ")
            if not switches or switches[0][2].split(": ", 1)[1] != name:
                got = switches[0][2] if switches else "nothing"
                problems.append(f"turn {example.turn}: label {chosen}, log switched in {got}")
    return len(result.examples), [f"{info.battle_id} {role} {p}" for p in problems]


def main():
    args = parse_args()
    if args.verify:
        checked, problems = 0, []
        for battle_id, text in zip(*load(args).select("battle_id", "text")):
            events = clean_log(text)
            info = read_info(events, battle_id)
            if battle_skip_reason(info):
                continue
            for role in ROLES:
                if not side_skip_reason(info, role):
                    n, side_problems = verify_side(events, info, role)
                    checked += n
                    problems += side_problems
        print(f"Labels checked: {checked:,}   problems: {len(problems)}")
        for problem in problems[:20]:
            print(f"  {problem}")
        sys.exit(1 if problems else 0)

    for battle_id, text in zip(*load(args).select("battle_id", "text")):
        events = clean_log(text)
        info = read_info(events, battle_id)
        reason = battle_skip_reason(info)
        if reason:
            print(f"\n=== {battle_id} skipped: {reason} ===")
            continue
        for role in [args.role] if args.role else ROLES:
            reason = side_skip_reason(info, role)
            if reason:
                print(f"\n=== {battle_id} as {role} skipped: {reason} ===")
            else:
                show_side(events, info, role)


if __name__ == "__main__":
    main()
