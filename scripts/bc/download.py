"""
Download the PokéChamp battle dataset and keep one format (gen9ou by default).

Source: https://huggingface.co/datasets/milkkarten/pokechamp (37 train and 5
test parquet shards, about 5.6 GB in all). Each shard is downloaded to the
cache, filtered to the chosen gamemode, and written to:

    data/raw/<gamemode>/train/part-XXXXX.parquet
    data/raw/<gamemode>/val/part-XXXXX.parquet     (about 2% of train, by battle)
    data/raw/<gamemode>/test/part-XXXXX.parquet    (the dataset's own test split)
    data/raw/<gamemode>/summary.json               (counts by split, elo and month)

Every rating bucket is kept here; the rating cutoff is a training setting.
Battles that appear twice are kept once, and a battle that is in the test
split is dropped from train/val, so the test split stays clean.

Run from the repo root with the venv active:
    python scripts/bc/download.py                   # everything
    python scripts/bc/download.py --max-shards 1    # quick check: 1 shard per split
    python scripts/bc/download.py --delete-shards   # free each shard after filtering
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import polars as pl
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

#Constants
REPO_ID = "milkkarten/pokechamp"
COLUMNS = ["battle_id", "gamemode", "elo", "month_year", "text"]
ELO_BUCKETS = ["1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800+"]


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and filter the PokéChamp dataset.")
    parser.add_argument("--gamemode", default="gen9ou",
                        help="format to keep, as in the dataset's gamemode column (default: gen9ou)")
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "data" / "hf",
                        help="where downloaded shards go (default: data/hf)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "raw",
                        help="where filtered battles go (default: data/raw)")
    parser.add_argument("--max-shards", type=int,
                        help="only use the first N shards of each split, for a quick check")
    parser.add_argument("--val-fraction", type=float, default=0.02,
                        help="share of train battles moved to val (default: 0.02)")
    parser.add_argument("--delete-shards", action="store_true",
                        help="delete each downloaded shard once it has been filtered")
    return parser.parse_args()


#Splits
def is_validation(battle_id: str, fraction: float) -> bool:
    """
    Stable train/val assignment from a hash of the battle id.

    md5 is used (not Python's hash()) so every machine and run agrees.
    """
    digest = hashlib.md5(battle_id.encode()).hexdigest()
    return int(digest[:8], 16) / 0x100000000 < fraction


#Shards
def list_shards(split: str, max_shards: int | None) -> list[str]:
    """Parquet shard paths for *split* in the dataset repo, in order."""
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    shards = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    return shards[:max_shards] if max_shards else shards


def filter_shard(path: Path, gamemode: str) -> pl.DataFrame:
    """Rows of one shard whose gamemode matches."""
    return (
        pl.scan_parquet(path)
        .select(COLUMNS)
        .filter(pl.col("gamemode") == gamemode)
        .collect()
    )


def write_part(df: pl.DataFrame, out_dir: Path, index: int):
    """Write *df* as part-XXXXX.parquet in *out_dir*, unless it's empty."""
    if df.height == 0:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_dir / f"part-{index:05d}.parquet")


#Summary
def count(df: pl.DataFrame, counters: dict[str, Counter], split: str):
    """Add *df*'s rows to the per-split elo and month counts."""
    counters[f"{split}/elo"].update(df["elo"].to_list())
    counters[f"{split}/month"].update(df["month_year"].to_list())
    counters["battles"][split] += df.height


def print_summary(summary: dict):
    print()
    print(f"=== {summary['gamemode']} battles kept ===")
    for split in ("train", "val", "test"):
        print(f"{split:5s}  {summary['battles'].get(split, 0):>9,}")

    print()
    print(f"{'elo':10s}" + "".join(f"{s:>10s}" for s in ("train", "val", "test")))
    for bucket in ELO_BUCKETS:
        row = [summary["elo"][s].get(bucket, 0) for s in ("train", "val", "test")]
        print(f"{bucket:10s}" + "".join(f"{n:>10,}" for n in row))

    print()
    months = sorted({m for s in summary["month"].values() for m in s})
    print(f"{'month':15s}" + "".join(f"{s:>10s}" for s in ("train", "val", "test")))
    for month in months:
        row = [summary["month"][s].get(month, 0) for s in ("train", "val", "test")]
        print(f"{month:15s}" + "".join(f"{n:>10,}" for n in row))
    print(f"\nDuplicates dropped: {summary['duplicates_dropped']:,}")


#Entry Point
def main():
    args = parse_args()
    out_root = args.out / args.gamemode
    if out_root.exists() and any(out_root.rglob("*.parquet")):
        raise SystemExit(f"{out_root} already has parquet files. Delete it first to rebuild.")

    counters = {key: Counter() for key in ("battles",)}
    for split in ("train", "val", "test"):
        counters[f"{split}/elo"] = Counter()
        counters[f"{split}/month"] = Counter()
    seen: set[str] = set()
    duplicates = 0

    #Test first, so battles that are also in train can be dropped from train
    for split in ("test", "train"):
        shards = list_shards(split, args.max_shards)
        for index, shard in enumerate(tqdm(shards, desc=f"{split} shards", unit="shard")):
            path = Path(hf_hub_download(REPO_ID, shard, repo_type="dataset", local_dir=args.cache))
            df = filter_shard(path, args.gamemode)

            #Drop battles already kept (repeats within a split, or train rows also in test)
            before = df.height
            df = df.unique(subset="battle_id", keep="first", maintain_order=True)
            df = df.filter(~pl.col("battle_id").is_in(list(seen)))
            duplicates += before - df.height
            seen.update(df["battle_id"].to_list())

            if split == "test":
                parts = {"test": df}
            else:
                #dtype is given so a shard with no matching rows still gives a Boolean series
                val = pl.Series(
                    [is_validation(b, args.val_fraction) for b in df["battle_id"]], dtype=pl.Boolean
                )
                parts = {"train": df.filter(~val), "val": df.filter(val)}

            for name, part in parts.items():
                write_part(part, out_root / name, index)
                count(part, counters, name)

            if args.delete_shards:
                path.unlink()

    summary = {
        "gamemode": args.gamemode,
        "source": REPO_ID,
        "max_shards": args.max_shards,
        "val_fraction": args.val_fraction,
        "battles": dict(counters["battles"]),
        "elo": {s: dict(counters[f"{s}/elo"]) for s in ("train", "val", "test")},
        "month": {s: dict(counters[f"{s}/month"]) for s in ("train", "val", "test")},
        "duplicates_dropped": duplicates,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"Written to {out_root}")


if __name__ == "__main__":
    main()
