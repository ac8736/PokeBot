import argparse
import asyncio
import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch
from poke_env import LocalhostServerConfiguration

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from pokebot.eval import matchup
from pokebot.eval.matchup import OPPONENTS, TeamRejected
from pokebot.model import load_checkpoint
from pokebot.teams import ORIGINAL_TEAMS, TEAM_SETS, load_team, team_set

FORMAT = "gen9ou"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Win rates of a BC checkpoint against poke-env's bots.")
    parser.add_argument("checkpoint", type=Path, help="weights to play with, e.g. checkpoints/bc/<run>/best.pt")
    parser.add_argument("--opponents", nargs="+", default=list(OPPONENTS),
                        help=f"bots to play: {', '.join(OPPONENTS)}, or a checkpoint (.pt) to play head to "
                             "head, in the same mode as ours (default: the three bots)")
    parser.add_argument("--teams", type=Path, nargs="+",
                        help="team files (default: the original four, balance, bulky_offense, sample and "
                             "weather_screens; not with --team-set)")
    parser.add_argument("--team-set", choices=TEAM_SETS,
                        help="play the teams teams/splits.json lists for this set instead of --teams "
                             "(default: none, i.e. --teams)")
    parser.add_argument("--n-per-pair", type=int, default=7,
                        help="battles per (bot team, opponent team) pair, per opponent and mode (default: 7, "
                             "so 112 per opponent and mode with 4 teams)")
    parser.add_argument("--modes", nargs="+", choices=["greedy", "sampled"], default=["greedy", "sampled"])
    parser.add_argument("--concurrency", type=int, default=8, help="battles played at once (default: 8)")
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    parser.add_argument("--save-replays", action="store_true",
                        help="save every battle as an HTML replay (open in a browser) in --replay-dir")
    parser.add_argument("--replay-dir", type=Path,
                        help="where replays go (default: replays/ next to the checkpoint)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.teams is not None and args.team_set is not None:
        parser.error("give either --teams or --team-set, not both")
    if args.team_set is not None:
        try:
            args.teams = team_set(args.team_set)
        except (ValueError, FileNotFoundError) as e:
            parser.error(f"--team-set: {e}")
    elif args.teams is None:
        args.teams = list(ORIGINAL_TEAMS)
    if args.replay_dir is None:
        args.replay_dir = args.checkpoint.parent / "replays"
    for name in args.opponents:
        if name not in OPPONENTS and not (name.endswith(".pt") and Path(name).exists()):
            parser.error(f"--opponents: {name} is neither one of {', '.join(OPPONENTS)} nor a checkpoint file")
    return args


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a win rate."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def team_name(path: Path) -> str:
    return path.stem.removesuffix(f"_{FORMAT}")


def opponent_label(name: str) -> str:
    """A bot's name, or a checkpoint's run name (checkpoints/bc/<run>/best.pt -> <run>)."""
    if name in OPPONENTS:
        return name
    path = Path(name)
    return path.parent.name if path.name == "best.pt" else path.stem


async def play_matchup(net, device, opponent_name: str, greedy: bool, teams: dict[str, str], args) -> dict:
    """Every (bot team, opponent team) pair against one bot in one mode (pokebot.eval.matchup.play_matchup)."""
    try:
        return await matchup.play_matchup(net, opponent_name, greedy, teams, args.n_per_pair, device=device,
                                          concurrency=args.concurrency, server=LocalhostServerConfiguration,
                                          replay_dir=args.replay_dir if args.save_replays else None)
    except TeamRejected as e:
        print("\nError: the server rejected the team.", file=sys.stderr)
        print(e, file=sys.stderr)
        sys.exit(1)


async def main():
    args = parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    net, state = load_checkpoint(args.checkpoint, device)
    teams = {team_name(p): load_team(p) for p in args.teams}
    print(f"Checkpoint: {args.checkpoint} (epoch {state.get('epoch')}) on {device}")
    print(f"Teams: {', '.join(teams)}   {args.n_per_pair} battles per pair, "
          f"{args.n_per_pair * len(teams) ** 2} per opponent and mode")

    results = {}
    for opponent_name, mode in itertools.product(args.opponents, args.modes):
        start = time.perf_counter()
        r = await play_matchup(net, device, opponent_name, mode == "greedy", teams, args)
        label = opponent_label(opponent_name)
        results[f"{label}/{mode}"] = r
        lo, hi = r["ci95"]
        teams_text = "  ".join(f"{k} {v:.0%}" for k, v in r["by_bot_team"].items())
        print(f"vs {label:9s} {mode:7s}  {r['wins']:3d}/{r['battles']:<3d} = {r['win_rate']:6.1%}  "
              f"[{lo:.0%}, {hi:.0%}]  {r['avg_turns']:.0f} turns  ({time.perf_counter() - start:.0f}s)   "
              f"by our team: {teams_text}", flush=True)

    if args.json:
        args.json.write_text(json.dumps({"checkpoint": str(args.checkpoint), "epoch": state.get("epoch"),
                                         "team_set": args.team_set, "teams": list(teams), "results": results},
                                        indent=1))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    asyncio.run(main())
