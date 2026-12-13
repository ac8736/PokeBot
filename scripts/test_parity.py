"""
Feature parity test: live battles and their replayed logs must encode the same.

Behavior cloning trains on states rebuilt from spectator logs
(pokebot/bc/replay.py), but the network plays on live battles. If
features.encode_battle gives different values for the same moment in the two,
the network learns from inputs it never sees in play. This test:

  1. Plays gen9ou battles on the local server between two players that pick
     random legal actions, each recording its live encoding every turn. By
     default one uses teams/sample_gen9ou.txt and the other
     teams/weather_screens_gen9ou.txt, which brings weather, terrain, screens,
     Choice items and pivot moves into play
  2. Reads the server's spectator log of each battle, lowercases it like the
     PokéChamp dataset, and replays it from each player's side
  3. Compares the encodings at the start of every turn, feature by feature

Everything has to match exactly, except our own Pokémon's item, ability and
moves: live play knows them from |request|, a replay only knows what they
revealed. For those the replay has to be either the live value or UNKNOWN
(and its moves a subset of the live ones). Forced switches aren't compared:
finding them in a replay is milestone 5's job.

Needs the server started by scripts/start_server.sh, which turns on battle
logs. Then:
    python scripts/test_parity.py
    python scripts/test_parity.py --n-battles 50
"""

import argparse
import asyncio
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from poke_env import LocalhostServerConfiguration
from poke_env.data import to_id_str
from poke_env.player import Player

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_DIR = PROJECT_ROOT / "pokemon-showdown" / "logs"

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot import vocab  # noqa: E402
from pokebot.accounts import unique_account  # noqa: E402
from pokebot.actions import action_to_order, legal_action_mask  # noqa: E402
from pokebot.bc.replay import Replayer, clean_log, collect_team_info, read_info  # noqa: E402
from pokebot.features import (  # noqa: E402
    FIELD_NUM,
    MOVE_NUM,
    MOVES_CAT,
    POKEMON_CAT,
    POKEMON_NUM,
    encode_battle,
)
from pokebot.slots import NUM_TEAM_SLOTS  # noqa: E402
from pokebot.teams import load_team  # noqa: E402

#Constants
FORMAT = "gen9ou"
TEAMS = [PROJECT_ROOT / "teams" / "sample_gen9ou.txt",
         PROJECT_ROOT / "teams" / "weather_screens_gen9ou.txt"]
LOG_WAIT_S = 10  #how long to wait for the server to write a finished battle's log
MAX_EXAMPLES = 3
#Our own Pokémon's private info: a replay may know less than live play
PRIVATE_NUM = {"item_known", "ability_known", "moves_known"}


#Players
class RecordingPlayer(Player):
    """Picks random legal actions and records its live encoding every turn."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rng = np.random.default_rng()
        #battle tag -> turn -> encoding at the start of that turn
        self.records: dict[str, dict[int, dict]] = defaultdict(dict)

    def choose_move(self, battle):
        if not battle.force_switch:
            self.records[battle.battle_tag].setdefault(battle.turn, encode_battle(battle))
        legal = np.flatnonzero(legal_action_mask(battle))
        action = int(self.rng.choice(legal)) if len(legal) else 0
        return action_to_order(self, battle, action)


#Replaying
#Events with an HP field, and its position
HP_FIELDS = {"switch": 4, "drag": 4, "replace": 4, "-damage": 3, "-heal": 3, "-sethp": 3}


def spectator_view(lines: list[str]) -> list[str]:
    """
    The server saves the full log, with exact HP for both sides ("238/514").
    Spectators, and so the PokéChamp logs, see whole percentages ("47/100"),
    rounded by Showdown's HP Percentage Mod (sim/pokemon.ts getHealth).
    """
    out = []
    for line in lines:
        event = line.split("|")
        index = HP_FIELDS.get(event[1]) if len(event) > 1 else None
        if index is not None and len(event) > index:
            match = re.fullmatch(r"(\d+)/(\d+)(.*)", event[index])
            if match:
                hp, max_hp, rest = int(match[1]), int(match[2]), match[3]
                percent = math.ceil(100 * hp / max_hp)
                if percent == 100 and hp < max_hp:
                    percent = 99
                event[index] = f"{percent}/100{rest}"
        out.append("|".join(event))
    return out


def find_log(battle_tag: str, since: float) -> Path:
    """
    The server's log file for *battle_tag*, written after *since* (a time.time()),
    waiting a little for it to be written.

    Battle numbers aren't unique over time (servers that shared logs/, a reset
    lastbattle.txt), so an older log with the same name may exist: only a log
    written since this run's battles started counts, and the newest wins.
    """
    deadline = time.monotonic() + LOG_WAIT_S
    while True:
        #The file is named after the room without its "battle-" prefix
        matches = [m for m in LOGS_DIR.glob(f"*/*/*/{battle_tag.removeprefix('battle-')}.log.json")
                   if m.stat().st_mtime >= since]
        if matches:
            return max(matches, key=lambda m: m.stat().st_mtime)
        if time.monotonic() > deadline:
            raise FileNotFoundError(
                f"No log for {battle_tag} in {LOGS_DIR}. Was the server started with "
                "scripts/start_server.sh (which turns on battle logs)?"
            )
        time.sleep(0.2)


def replay_encodings(battle_tag: str, username: str, since: float) -> dict[int, dict]:
    """Encodings at the start of every turn, from the replayed log (written after *since*), for *username*'s side."""
    record = json.loads(find_log(battle_tag, since).read_text())
    text = "\n".join(spectator_view(record["log"])).lower()  #the dataset's logs are lowercased

    events = clean_log(text)
    info = read_info(events, battle_tag)
    role = next(r for r, name in info.players.items() if to_id_str(name) == to_id_str(username))

    encodings = {}
    previous = None
    for event, battle in Replayer(events, info, role, collect_team_info(events, role)):
        #The battle as it was right after |turn|N is the state turn N's decision sees
        if previous is not None and previous[1] == "turn":
            encodings[int(previous[2])] = encode_battle(battle, forced_switch=False)
        previous = event
    return encodings


#Comparing
def compare(live: dict, replay: dict) -> list[tuple[str, str]]:
    """Mismatches between two encodings of one moment, as (feature, details) pairs."""
    problems = []

    def check(name, live_value, replay_value):
        if not np.allclose(live_value, replay_value, atol=1e-6):
            problems.append((name, f"live {live_value} vs replay {replay_value}"))

    for i, name in enumerate(FIELD_NUM):
        check(f"field.{name}", live["field_num"][i], replay["field_num"][i])

    for row in range(2 * NUM_TEAM_SLOTS):
        ours = row < NUM_TEAM_SLOTS
        side = "ours" if ours else "opp"
        for i, name in enumerate(POKEMON_NUM):
            if not (ours and name in PRIVATE_NUM):
                check(f"{side}.{name}", live["pokemon_num"][row, i], replay["pokemon_num"][row, i])

        live_cat, replay_cat = live["pokemon_cat"][row], replay["pokemon_cat"][row]
        for i, name in enumerate(POKEMON_CAT):
            if not ours or name in ("species", "tera_type"):
                if not name.startswith("move"):
                    check(f"{side}.{name}", live_cat[i], replay_cat[i])
            elif name in ("item", "ability") and replay_cat[i] not in (live_cat[i], vocab.UNKNOWN):
                problems.append((f"ours.{name}", f"live {live_cat[i]} vs replay {replay_cat[i]}"))

        #Move ids: the opponent's have to match, ours have to be a subset
        live_moves = set(live_cat[4:]) - {vocab.NONE, vocab.UNKNOWN}
        replay_moves = set(replay_cat[4:]) - {vocab.NONE, vocab.UNKNOWN}
        if (not ours and live_moves != replay_moves) or not replay_moves <= live_moves:
            problems.append((f"{side}.moves", f"live {sorted(live_moves)} vs replay {sorted(replay_moves)}"))

    #Our active Pokémon's move slots, matched by move id since a replay may
    #know fewer moves and so fill the slots differently
    live_slots = {m: i for i, m in enumerate(live["moves_cat"][:, 0]) if m != vocab.NONE}
    for j, move in enumerate(replay["moves_cat"][:, 0]):
        if move == vocab.NONE:
            continue
        if move not in live_slots:
            problems.append(("move_slot.unknown_move", f"replay has move {vocab.name_of('moves', move)}"))
            continue
        i = live_slots[move]
        check("move_slot.type", live["moves_cat"][i, MOVES_CAT.index("type")],
              replay["moves_cat"][j, MOVES_CAT.index("type")])
        for k, name in enumerate(MOVE_NUM):
            check(f"move_slot.{name}", live["moves_num"][i, k], replay["moves_num"][j, k])
    return problems


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check live and replayed encodings match.")
    parser.add_argument("--n-battles", type=int, default=20, help="battles to play (default: 20)")
    parser.add_argument("--teams", type=Path, nargs=2, default=TEAMS,
                        help="team files for the two players (default: sample_gen9ou.txt "
                             "and weather_screens_gen9ou.txt)")
    return parser.parse_args()


#Entry Point
async def main():
    args = parse_args()
    common = dict(battle_format=FORMAT, server_configuration=LocalhostServerConfiguration)
    players = [
        RecordingPlayer(unique_account(name), team=load_team(team), **common)
        for name, team in zip(("ParityA", "ParityB"), args.teams)
    ]

    print(f"Playing {args.n_battles} battle(s) of {FORMAT}")
    started = time.time() - 1.0  #1 s of slack for the file system's timestamp resolution
    await players[0].battle_against(players[1], n_battles=args.n_battles)

    mismatches = Counter()
    examples = defaultdict(list)
    compared = 0
    known = Counter()  #how much of our own team the replay knew
    for player in players:
        for battle_tag, live_turns in player.records.items():
            replay_turns = replay_encodings(battle_tag, player.username, started)
            for turn, live in live_turns.items():
                if turn not in replay_turns:
                    mismatches["missing_turn"] += 1
                    continue
                replay = replay_turns[turn]
                compared += 1
                for feature, details in compare(live, replay):
                    mismatches[feature] += 1
                    if len(examples[feature]) < MAX_EXAMPLES:
                        examples[feature].append(f"{battle_tag} {player.username} turn {turn}: {details}")

                ours = slice(0, NUM_TEAM_SLOTS)
                known["moves live"] += (live["pokemon_cat"][ours, 4:] > vocab.UNKNOWN).sum()
                known["moves replay"] += (replay["pokemon_cat"][ours, 4:] > vocab.UNKNOWN).sum()

    print(f"Turns compared: {compared} (both sides of {args.n_battles} battles)")
    if known["moves live"]:
        print(f"Own moves known in replay: {known['moves replay'] / known['moves live']:.1%} of live")

    if mismatches:
        print(f"\n--- Mismatches: {sum(mismatches.values())} ---")
        for feature, count in mismatches.most_common():
            print(f"{count:6d}  {feature}")
            for example in examples[feature]:
                print(f"          e.g. {example[:220]}")
        sys.exit(1)
    print("Live and replayed encodings match.")


if __name__ == "__main__":
    asyncio.run(main())
