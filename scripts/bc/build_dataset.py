"""
Build behavior cloning shards from the filtered battles (milestone 5).

Reads data/raw/gen9ou/{train,val,test} (from download.py), extracts every
decision from both sides of each battle (pokebot/bc/extract.py) and writes:

    data/bc/gen9ou/<split>/shard-XXXXX.npz   about 200K examples each
    data/bc/gen9ou/meta.json                 versions, columns, counts, skips

Each shard holds, per example:

    pokemon_cat, moves_cat              int16    encoder ids
    pokemon_num, moves_num, field_num   float16  encoder numbers
    mask        (14,) bool    legal actions (approximate, see extract.py)
    action      int8          the action chosen
    kind        int8          index into extract.KINDS (move, tera, switch, forced_switch)
    outcome     int8          +1 if this side won the battle, -1 if it lost
    rating      int16         this side's ladder rating, -1 if unknown
    elo         int8          index of the battle's elo bucket (download.ELO_BUCKETS)
    rated       bool          ladder battle (not a challenge)
    turn        int16
    battle      int32         index into battle_ids
plus battle_ids (the battles in the shard) and roles (int8, 0 = p1, 1 = p2).

Only battles from --min-elo up are kept (default 1400; ratings are stored, so
training can raise the cutoff). Shards are float16 to keep the dataset small.

Run from the repo root with the venv active:
    python scripts/bc/build_dataset.py
    python scripts/bc/build_dataset.py --max-battles 2000 --out data/bc/sample
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
from tqdm import tqdm

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot import features  # noqa: E402
from pokebot.bc.extract import KINDS, SKIP_REASONS, extract_side  # noqa: E402
from pokebot.bc.replay import (  # noqa: E402
    ROLES,
    ReplayError,
    battle_skip_reason,
    clean_log,
    collect_team_info,
    read_info,
    side_skip_reason,
)
from pokebot.vocab import VOCAB_PATH  # noqa: E402

#Constants
ELO_BUCKETS = ["1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800+"]
SHARD_SIZE = 200_000
CHUNK_SIZE = 64  #battles per task sent to a worker
OBS_DTYPES = {key: (np.int16 if key.endswith("_cat") else np.float16) for key in features.SHAPES}


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build behavior cloning shards.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "gen9ou",
                        help="filtered battles from download.py (default: data/raw/gen9ou)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "bc" / "gen9ou",
                        help="where shards go (default: data/bc/gen9ou)")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--min-elo", default="1400", choices=[b.split("-")[0].rstrip("+") for b in ELO_BUCKETS],
                        help="lowest elo bucket kept (default: 1400)")
    parser.add_argument("--max-battles", type=int, help="only this many battles per split, for a quick run")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="processes (default: all cores)")
    return parser.parse_args()


#Workers
def process_battle(battle_id: str, text: str, elo: str) -> tuple[dict | None, Counter]:
    """Examples from both sides of one battle as arrays, plus counts for the summary."""
    stats = Counter()
    events = clean_log(text)
    info = read_info(events, battle_id)
    reason = battle_skip_reason(info)
    if reason:
        stats[f"battle_skip/{reason}"] += 1
        return None, stats
    stats["battles"] += 1

    rows = []
    for role in ROLES:
        reason = side_skip_reason(info, role)
        if reason:
            stats[f"side_skip/{reason}"] += 1
            continue
        try:
            result = extract_side(events, info, role, collect_team_info(events, role))
        except ReplayError as e:
            stats[f"side_fail/{type(e.cause).__name__} on |{e.event[1]}|"] += 1
            continue
        stats["sides"] += 1
        for name, count in result.skips.items():
            stats[f"decision_skip/{name}"] += count
        outcome = 1 if info.winner == role else -1
        rating = info.ratings.get(role) or -1
        for example in result.examples:
            stats[f"examples/{example.kind}"] += 1
            rows.append((example, outcome, rating, ROLES.index(role)))

    if not rows:
        return None, stats
    arrays = {key: np.stack([r[0].obs[key] for r in rows]).astype(OBS_DTYPES[key]) for key in features.SHAPES}
    arrays.update(
        mask=np.stack([r[0].mask for r in rows]),
        action=np.array([r[0].action for r in rows], dtype=np.int8),
        kind=np.array([KINDS.index(r[0].kind) for r in rows], dtype=np.int8),
        outcome=np.array([r[1] for r in rows], dtype=np.int8),
        rating=np.array([r[2] for r in rows], dtype=np.int16),
        role=np.array([r[3] for r in rows], dtype=np.int8),
        turn=np.array([r[0].turn for r in rows], dtype=np.int16),
        elo=np.full(len(rows), ELO_BUCKETS.index(elo), dtype=np.int8),
        rated=np.full(len(rows), info.rated, dtype=bool),
    )
    arrays["battle_id"] = battle_id
    return arrays, stats


def process_chunk(chunk: list[tuple[str, str, str]]) -> list[tuple[dict | None, Counter]]:
    return [process_battle(*battle) for battle in chunk]


#Shards
class ShardWriter:
    """Collects per-battle arrays and writes a shard every SHARD_SIZE examples."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.pending: list[dict] = []
        self.pending_size = 0
        self.shards = 0

    def add(self, arrays: dict):
        self.pending.append(arrays)
        self.pending_size += len(arrays["action"])
        if self.pending_size >= SHARD_SIZE:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        battle_ids = [a["battle_id"] for a in self.pending]
        keys = [k for k in self.pending[0] if k != "battle_id"]
        shard = {key: np.concatenate([a[key] for a in self.pending]) for key in keys}
        shard["battle"] = np.concatenate([
            np.full(len(a["action"]), i, dtype=np.int32) for i, a in enumerate(self.pending)
        ])
        shard["battle_ids"] = np.array(battle_ids)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.out_dir / f"shard-{self.shards:05d}.npz", **shard)
        self.shards += 1
        self.pending, self.pending_size = [], 0


#Inputs
def read_battles(data: Path, split: str, min_elo: str, max_battles: int | None) -> list[tuple[str, str, str]]:
    """(battle_id, text, elo) for the battles of *split* in the kept elo buckets."""
    kept = ELO_BUCKETS[[b.split("-")[0].rstrip("+") for b in ELO_BUCKETS].index(min_elo):]
    frame = (
        pl.scan_parquet(str(data / split / "*.parquet"))
        .select("battle_id", "text", "elo")
        .filter(pl.col("elo").is_in(kept))
    )
    if max_battles:
        frame = frame.head(max_battles)
    df = frame.collect()
    return list(zip(df["battle_id"], df["text"], df["elo"]))


#Summary
def summarize(split: str, stats: Counter, elapsed: float) -> dict:
    examples = {k.split("/", 1)[1]: v for k, v in stats.items() if k.startswith("examples/")}
    skipped = {k.split("/", 1)[1]: v for k, v in stats.items() if k.startswith("decision_skip/")}
    total_examples = sum(examples.values())
    total_decisions = total_examples + sum(skipped.values())
    summary = {
        "battles": stats["battles"],
        "sides": stats["sides"],
        "examples": total_examples,
        "examples_by_kind": examples,
        "decision_skips": skipped,
        "decision_skip_rate": sum(skipped.values()) / max(total_decisions, 1),
        "battle_skips": {k.split("/", 1)[1]: v for k, v in stats.items() if k.startswith("battle_skip/")},
        "side_skips": {k.split("/", 1)[1]: v for k, v in stats.items() if k.startswith("side_skip/")},
        "side_failures": {k.split("/", 1)[1]: v for k, v in stats.items() if k.startswith("side_fail/")},
        "seconds": round(elapsed, 1),
    }
    print(f"\n=== {split} ===")
    print(f"Battles {summary['battles']:,}   sides {summary['sides']:,}   examples {total_examples:,}"
          f"   ({elapsed / 60:.1f} min)")
    for kind in KINDS:
        print(f"  {kind:14s} {examples.get(kind, 0):>10,}")
    print(f"Decisions skipped: {sum(skipped.values()):,} ({summary['decision_skip_rate']:.1%})")
    for reason in SKIP_REASONS:
        print(f"  {reason:14s} {skipped.get(reason, 0):>10,}")
    for title in ("battle_skips", "side_skips", "side_failures"):
        if summary[title]:
            print(f"{title}: {summary[title]}")
    return summary


#Entry Point
def main():
    args = parse_args()
    if args.out.exists() and any(args.out.rglob("*.npz")):
        sys.exit(f"{args.out} already has shards. Delete it first to rebuild.")

    meta = {
        "encoder_version": features.ENCODER_VERSION,
        "vocab_sha256": hashlib.sha256(VOCAB_PATH.read_bytes()).hexdigest(),
        "columns": {
            "pokemon_cat": features.POKEMON_CAT, "pokemon_num": features.POKEMON_NUM,
            "moves_cat": features.MOVES_CAT, "moves_num": features.MOVE_NUM,
            "field_num": features.FIELD_NUM,
        },
        "kinds": KINDS,
        "elo_buckets": ELO_BUCKETS,
        "min_elo": args.min_elo,
        "max_battles": args.max_battles,
        "splits": {},
    }

    with Pool(args.workers) as pool:
        for split in args.splits:
            battles = read_battles(args.data, split, args.min_elo, args.max_battles)
            chunks = [battles[i:i + CHUNK_SIZE] for i in range(0, len(battles), CHUNK_SIZE)]
            writer = ShardWriter(args.out / split)
            stats = Counter()
            start = time.perf_counter()
            with tqdm(total=len(battles), desc=split, unit="battle") as progress:
                for results in pool.imap_unordered(process_chunk, chunks):
                    for arrays, battle_stats in results:
                        stats.update(battle_stats)
                        if arrays is not None:
                            writer.add(arrays)
                    progress.update(len(results))
            writer.flush()
            meta["splits"][split] = summarize(split, stats, time.perf_counter() - start)
            meta["splits"][split]["shards"] = writer.shards

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
