"""
Online evaluation of behavior cloning checkpoints (milestone 7, BC_PLAN section 5).

Plays a checkpoint against poke-env's built-in bots on the local server, in
Gen 9 OU, with every pairing of the team files (bot team x opponent team), and
reports win rates greedy (always the most likely action) and sampled.

Start the server first, then:
    python scripts/bc_play.py checkpoints/bc/v3-preview/best.pt
    python scripts/bc_play.py checkpoints/bc/v3-preview/best.pt --opponents heuristic --n-per-pair 20
    python scripts/bc_play.py checkpoints/bc/v3-preview/best.pt --json checkpoints/bc/v3-preview/play.json
    python scripts/bc_play.py checkpoints/bc/v3-preview/best.pt --opponents heuristic --modes greedy \
        --n-per-pair 1 --save-replays          (HTML replays in checkpoints/bc/v3-preview/replays/)

BC is done when it clearly beats SimpleHeuristicsPlayer ("heuristic").

Head to head against another checkpoint (both sides in the same mode), to compare runs:
    python scripts/bc_play.py checkpoints/bc/new/best.pt --opponents checkpoints/bc/v3-preview/best.pt
"""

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

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Lets this script import the pokebot package and run_demo from the repo root
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from pokebot.accounts import unique_account  # noqa: E402
from pokebot.model import load_checkpoint  # noqa: E402
from pokebot.player import PokeBotPlayer  # noqa: E402
from pokebot.teams import TEAMS_DIR, load_team  # noqa: E402
from run_demo import OPPONENTS, TeamRejectedWatcher, play  # noqa: E402

#Constants
FORMAT = "gen9ou"


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Win rates of a BC checkpoint against poke-env's bots.")
    parser.add_argument("checkpoint", type=Path, help="weights to play with, e.g. checkpoints/bc/<run>/best.pt")
    parser.add_argument("--opponents", nargs="+", default=list(OPPONENTS),
                        help=f"bots to play: {', '.join(OPPONENTS)}, or a checkpoint (.pt) to play head to "
                             "head, in the same mode as ours (default: the three bots)")
    parser.add_argument("--teams", type=Path, nargs="+",
                        help=f"team files (default: every *_{FORMAT}.txt in teams/)")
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
    if args.teams is None:
        args.teams = sorted(TEAMS_DIR.glob(f"*_{FORMAT}.txt"))
    if args.replay_dir is None:
        args.replay_dir = args.checkpoint.parent / "replays"
    for name in args.opponents:
        if name not in OPPONENTS and not (name.endswith(".pt") and Path(name).exists()):
            parser.error(f"--opponents: {name} is neither one of {', '.join(OPPONENTS)} nor a checkpoint file")
    return args


#Statistics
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


#Battles
async def play_matchup(net, device, opponent_name: str, greedy: bool, teams: dict[str, str], args) -> dict:
    """Every (bot team, opponent team) pair against one bot in one mode."""
    first = next(iter(teams.values()))
    common = dict(battle_format=FORMAT, server_configuration=LocalhostServerConfiguration,
                  max_concurrent_battles=args.concurrency, team=first)
    #Only our side saves replays, so each battle is written once
    replays = False
    if args.save_replays:
        args.replay_dir.mkdir(parents=True, exist_ok=True)
        replays = str(args.replay_dir)
    bot = PokeBotPlayer(unique_account("PokeBot"), net=net, device=device, greedy=greedy,
                        save_replays=replays, **common)
    if opponent_name in OPPONENTS:
        opponent = OPPONENTS[opponent_name](unique_account(opponent_name.capitalize()), **common)
    else:  #another checkpoint, playing in the same mode as ours
        opp_net, _ = load_checkpoint(Path(opponent_name), device)
        opponent = PokeBotPlayer(unique_account("Rival"), net=opp_net, device=device, greedy=greedy, **common)
    watcher = TeamRejectedWatcher()
    bot.logger.addHandler(watcher)
    opponent.logger.addHandler(watcher)

    pairs = {}
    for (bot_team, bot_text), (opp_team, opp_text) in itertools.product(teams.items(), repeat=2):
        bot.update_team(bot_text)
        opponent.update_team(opp_text)
        won_before, done_before = bot.n_won_battles, bot.n_finished_battles
        await play(bot, opponent, args.n_per_pair, watcher)
        pairs[f"{bot_team} vs {opp_team}"] = {
            "wins": bot.n_won_battles - won_before,
            "battles": bot.n_finished_battles - done_before,
        }

    battles = list(bot.battles.values())
    wins, n = bot.n_won_battles, bot.n_finished_battles
    lo, hi = wilson(wins, n)
    by_bot_team = {}
    for name in teams:
        w = sum(p["wins"] for k, p in pairs.items() if k.startswith(f"{name} vs "))
        b = sum(p["battles"] for k, p in pairs.items() if k.startswith(f"{name} vs "))
        by_bot_team[name] = w / b if b else float("nan")
    return {
        "wins": wins, "battles": n, "ties": bot.n_tied_battles, "win_rate": wins / n if n else float("nan"),
        "ci95": [lo, hi], "avg_turns": sum(b.turn for b in battles) / len(battles),
        "ms_per_decision": sum(bot.decision_times_ms) / len(bot.decision_times_ms),
        "by_bot_team": by_bot_team, "pairs": pairs,
    }


#Entry Point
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
                                         "teams": list(teams), "results": results}, indent=1))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    asyncio.run(main())
