"""
Play against PokeBot yourself, from the Showdown web client.

The bot logs in to the local server under a fixed name and accepts challenges
from anyone (or only from --from). You connect with a browser and challenge it.

1. Start the server:              .\\scripts\\start_server.ps1
2. In another terminal:           python scripts/play_human.py
3. Open http://localhost:8000 in a browser, pick any username, then
   "Find a user" -> type the bot's name (default PokeBot) -> Challenge,
   format [Gen 9] OU, with a team you built in the Teambuilder
   (Import from text accepts any file in teams/).

Examples:
    python scripts/play_human.py
    python scripts/play_human.py --checkpoint models/bc/bc-best/best.pt --n-battles 3
    python scripts/play_human.py --team teams/stall_gen9ou.txt --sampled --verbose
    python scripts/play_human.py --format gen9randombattle
"""

import argparse
import asyncio
import sys
from pathlib import Path

import torch
from poke_env import AccountConfiguration, LocalhostServerConfiguration

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.model import load_checkpoint  # noqa: E402
from pokebot.player import PokeBotPlayer  # noqa: E402
from pokebot.teams import DEFAULT_TEAMS, load_team  # noqa: E402

#Constants
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "ppo" / "bcppo-sparse-s0" / "best.pt"  #strongest committed model


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags."""
    parser = argparse.ArgumentParser(description="Wait for your challenge on the local server and play PokeBot.")
    parser.add_argument("--name", default="PokeBot",
                        help="the bot's username, the one you challenge (default: PokeBot)")
    parser.add_argument("--from", dest="challenger",
                        help="only accept challenges from this username (default: anyone)")
    parser.add_argument("--n-battles", type=int, default=1,
                        help="how many of your challenges to accept before exiting (default: 1)")
    parser.add_argument("--format", default="gen9ou",
                        help="Showdown battle format; challenge in this one (default: gen9ou)")
    parser.add_argument("--team", type=Path,
                        help="the bot's team file (default for gen9ou: teams/sample_gen9ou.txt)")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help=f"weights to play with (default: {DEFAULT_CHECKPOINT.relative_to(PROJECT_ROOT)})")
    parser.add_argument("--sampled", action="store_true",
                        help="sample actions from the policy instead of always taking the top one")
    parser.add_argument("--verbose", action="store_true",
                        help="print the bot's top actions and value estimate every turn (spoils its plans!)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="where to run the network (default: auto)")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was given, but torch can't see a GPU. Use --device cpu or auto")
    if args.team is None:
        args.team = DEFAULT_TEAMS.get(args.format)
    if "randombattle" not in args.format and args.team is None:
        parser.error(f"--team is required for {args.format}")
    if args.n_battles < 1:
        parser.error("--n-battles must be at least 1")
    if len(args.name) > 18:
        parser.error("--name can be at most 18 characters (Showdown's limit)")
    return args


#Player
class HumanFacingBot(PokeBotPlayer):
    """PokeBotPlayer that says why it ignores a challenge, instead of ignoring it silently."""

    async def _handle_challenge_request(self, split_message):
        challenger = split_message[2].strip()
        fmt = split_message[5] if len(split_message) >= 6 else "?"
        if challenger != self.username and fmt != self._format:
            print(f"Ignored {challenger}'s challenge: it's in {fmt}, but the bot plays {self._format}. "
                  f"Cancel it and challenge again in that format (or restart with --format {fmt}).")
        await super()._handle_challenge_request(split_message)


#Entry Point
async def main():
    args = parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    net, _ = load_checkpoint(args.checkpoint, device)

    bot = HumanFacingBot(
        AccountConfiguration(args.name, None),
        net=net,
        greedy=not args.sampled,
        verbose=args.verbose,
        battle_format=args.format,
        server_configuration=LocalhostServerConfiguration,
        team=load_team(args.team) if args.team else None,
        start_timer_on_battle_start=False,  #take your time
    )

    print(f"Bot:     {args.name}  ({args.checkpoint}, {'sampled' if args.sampled else 'greedy'}, on {device})")
    print(f"Format:  {args.format}")
    if args.team:
        print(f"Team:    {args.team}")
    print()
    print("Open http://localhost:8000, choose a username, click 'Find a user',")
    print(f"type {args.name}, and challenge it to {args.format}.")
    who = args.challenger or "anyone"
    print(f"Waiting for {args.n_battles} challenge(s) from {who}... (Ctrl+C to quit)")

    await bot.accept_challenges(args.challenger, args.n_battles)

    print()
    print("=== Results (bot's view) ===")
    for battle in bot.battles.values():
        result = "bot won" if battle.won else ("you won" if battle.lost else "tie")
        print(f"{battle.battle_tag}: {result} in {battle.turn} turns vs {battle.opponent_username}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
