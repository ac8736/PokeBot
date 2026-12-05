import argparse
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.bc.replay import (
    ROLES,
    ReplayError,
    Replayer,
    battle_skip_reason,
    clean_log,
    collect_team_info,
    read_info,
    side_skip_reason,
)

MAX_EXAMPLES = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay sample battles from both sides.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gen9ou",
                        help="filtered battles from download.py (default: data/raw/gen9ou)")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--n", type=int, default=1000, help="battles to sample (default: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed (default: 0)")
    return parser.parse_args()


def sample_battles(data: Path, split: str, n: int, seed: int) -> pl.DataFrame:
    """*n* random battles (battle_id, text) from one split."""
    files = str(data / split / "*.parquet")
    total = pl.scan_parquet(files).select(pl.len()).collect().item()
    rows = np.random.default_rng(seed).choice(total, size=min(n, total), replace=False)
    return (
        pl.scan_parquet(files)
        .select("battle_id", "text")
        .with_row_index()
        .filter(pl.col("index").is_in(rows.tolist()))
        .collect()
    )


def template(message: str) -> str:
    """Group similar messages: quoted text and numbers become placeholders."""
    message = re.sub(r"'[^']*'", "'…'", message)
    message = re.sub(r"\[[^\]]*\]", "[…]", message)
    return re.sub(r"\d+", "N", message)[:150]


class Collector(logging.Handler):
    """Counts messages from poke-env's shared logger instead of printing them."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def check_battle(battle, info, role) -> list[str]:
    """Problems with a finished replay, as short reason strings."""
    problems = []
    if not battle.finished:
        problems.append("not_finished")
    if battle.won != (info.winner == role):
        problems.append("wrong_outcome")
    if len(battle.team) != 6:
        problems.append(f"team_size_{len(battle.team)}")
    if any(len(p.moves) > 4 for p in battle.team.values() if not p.transformed):
        problems.append("more_than_4_moves")
    return problems


def main():
    args = parse_args()
    battles = sample_battles(args.data, args.split, args.n, args.seed)

    shared = Collector()
    shared_logger = logging.getLogger("poke-env")
    shared_logger.addHandler(shared)
    shared_logger.propagate = False
    for handler in list(shared_logger.handlers):
        if handler is not shared:
            shared_logger.removeHandler(handler)
    print(f"Replaying {battles.height} {args.split} battles from both sides")

    battle_skips = Counter()
    side_skips = Counter()
    failures = Counter()
    problems = Counter()
    warnings = Counter()
    examples = defaultdict(list)
    coverage = Counter()
    replayed = 0
    start = time.perf_counter()

    def note(counter, reason, battle_id, detail=""):
        counter[reason] += 1
        if len(examples[reason]) < MAX_EXAMPLES:
            examples[reason].append(f"{battle_id} {detail}".strip())

    for battle_id, text in tqdm(zip(battles["battle_id"], battles["text"]), total=battles.height):
        events = clean_log(text)
        info = read_info(events, battle_id)
        reason = battle_skip_reason(info)
        if reason:
            battle_skips[reason] += 1
            continue

        for role in ROLES:
            reason = side_skip_reason(info, role)
            if reason:
                side_skips[reason] += 1
                continue

            hindsight = collect_team_info(events, role)
            replayer = Replayer(events, info, role, hindsight)
            try:
                battle = replayer.run()
            except ReplayError as e:
                shared.messages.clear()
                note(failures, f"{type(e.cause).__name__} on |{e.event[1]}|", battle_id, f"{role}: {e}")
                continue

            replayed += 1
            for message in replayer.warnings + shared.messages:
                note(warnings, template(message), battle_id, f"{role}: {message}")
            shared.messages.clear()
            for problem in check_battle(battle, info, role):
                note(problems, problem, battle_id, role)
            for known in hindsight.values():
                coverage["pokemon"] += 1
                coverage[f"{len(known.moves)} moves"] += 1
                coverage["item known"] += known.item is not None
                coverage["ability known"] += known.ability is not None
                coverage["tera seen"] += known.tera_type is not None

    elapsed = time.perf_counter() - start

    def show(title, counter):
        print(f"\n--- {title}: {sum(counter.values())} ---")
        for reason, count in counter.most_common():
            print(f"{count:7d}  {reason}")
            for example in examples.get(reason, []):
                print(f"           e.g. {example[:200]}")

    show("Battles skipped", battle_skips)
    show("Sides skipped", side_skips)
    print(f"\nSides replayed:  {replayed} ({elapsed:.1f} s, {1000 * elapsed / max(replayed, 1):.1f} ms each)")
    show("Replay failures", failures)
    show("Checks that didn't hold", problems)
    show("poke-env warnings", warnings)

    total = max(coverage["pokemon"], 1)
    print("\n--- Hindsight fill-in of our own Pokémon ---")
    for key in ["4 moves", "3 moves", "2 moves", "1 moves", "0 moves",
                "item known", "ability known", "tera seen"]:
        print(f"{coverage[key] / total:7.1%}  {key}")

    if failures or problems:
        sys.exit(1)
    print("\nAll replays finished with no errors.")


if __name__ == "__main__":
    main()
