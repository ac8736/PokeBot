"""
Test for pokebot/actions.py and pokebot/slots.py against the local Showdown server.

Plays battles (3 gen9ou games with teams/sample_gen9ou.txt by default) with a
player that picks a random legal action from legal_action_mask every turn, and
checks that:

  - every chosen action turns into a legal order, and Showdown rejects none
  - every switch the server offers has a legal switch action
  - the active Pokémon's switch action is never legal
  - team slots keep the same Pokémon for the whole battle
  - move slots are sorted by move id
  - with team preview, opponent slots follow the preview order and each
    revealed Pokémon sits in its own slot

Start the server first, then in another terminal:
    python scripts/test_actions.py
    python scripts/test_actions.py --format gen9randombattle
"""

import argparse
import asyncio
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from poke_env import LocalhostServerConfiguration, MaxBasePowerPlayer
from poke_env.player import DefaultBattleOrder, Player

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.accounts import unique_account  # noqa: E402
from pokebot.actions import (  # noqa: E402
    NUM_ACTIONS,
    SWITCH_START,
    TERA_START,
    action_to_order,
    legal_action_mask,
)
from pokebot.features import SHAPES, encode_battle  # noqa: E402
from pokebot.slots import move_slots, opponent_slots, species_key, team_slots  # noqa: E402
from pokebot.teams import DEFAULT_TEAMS, load_team  # noqa: E402


#Test Helpers
class RejectedOrderCounter(logging.Handler):
    """
    Collects Showdown's error replies.

    poke-env logs them and quietly retries, so without this a rejected order
    would go unnoticed.
    """

    def __init__(self):
        super().__init__()
        self.errors = []

    def emit(self, record):
        if "Error message received" in record.getMessage():
            self.errors.append(record.getMessage())


class RandomMaskPlayer(Player):
    """
    Picks a uniformly random legal action and checks the order it turns into.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rng = np.random.default_rng()
        self.stats = Counter()
        self.failures = []
        #battle tag -> species keys of our team slots on the first turn
        self.first_team_order: dict[str, list] = {}

    def choose_move(self, battle):
        #poke-env runs choose_move in a background task, where an exception just
        #stalls the battle and the script hangs instead of failing. So failures get
        #recorded, a safe default order goes out, and main() fails at the end
        try:
            self.check_slots(battle)
            return self.choose_and_check(battle)
        except Exception as e:
            self.failures.append(f"{battle.battle_tag} turn {battle.turn}: {type(e).__name__}: {e}")
            return self.choose_default_move()

    def check_slots(self, battle):
        """Assert the slot orders from pokebot.slots are fixed and consistent."""
        team = [species_key(p) if p else None for p in team_slots(battle)]
        first = self.first_team_order.setdefault(battle.battle_tag, team)
        assert team == first, f"team slots changed: {first} -> {team}"

        move_ids = [m.id for m in move_slots(battle) if m is not None]
        assert move_ids == sorted(move_ids), f"move slots not sorted: {move_ids}"

        preview = battle.teampreview_opponent_team
        if preview:
            expected = sorted({species_key(p) for p in preview})
            for key, pokemon in zip(expected, opponent_slots(battle)):
                assert pokemon is None or species_key(pokemon) == key, (
                    f"opponent slot for {key} holds {species_key(pokemon)}"
                )
            placed = sum(p is not None for p in opponent_slots(battle))
            assert placed == len(battle.opponent_team), (
                f"{len(battle.opponent_team)} opponents revealed, {placed} placed in slots"
            )

        obs = encode_battle(battle)
        for key, shape in SHAPES.items():
            assert obs[key].shape == shape, f"{key} has shape {obs[key].shape}, expected {shape}"
            assert np.isfinite(obs[key]).all(), f"{key} has NaN or inf"

    def choose_and_check(self, battle):
        """Pick a random legal action for *battle* and assert its order is legal."""
        mask = legal_action_mask(battle)
        assert mask.shape == (NUM_ACTIONS,)

        #The mask can't hide a legal switch, so every Pokémon the server offers
        #needs a team slot
        assert mask[SWITCH_START:].sum() == len(battle.available_switches), (
            f"mask has {mask[SWITCH_START:].sum()} switches, "
            f"server offers {len(battle.available_switches)}"
        )

        #Switching to the Pokémon that's already out is never legal
        for i, pokemon in enumerate(team_slots(battle)):
            if pokemon is not None and pokemon.active:
                assert not mask[SWITCH_START + i], "active Pokémon's switch action is legal"

        legal = np.flatnonzero(mask)
        action = int(self.rng.choice(legal)) if len(legal) else 0
        order = action_to_order(self, battle, action)

        if isinstance(order, DefaultBattleOrder):
            #Fallback case (Struggle, Recharge, or nothing legal)
            self.stats["fallback"] += 1
            return order

        assert mask[action], f"chose illegal action {action}"
        if action < SWITCH_START:
            #A move order has to use a move the server lists as usable, and only
            #Terastallize when that's allowed
            available_ids = {move.id for move in battle.available_moves}
            assert order.order.id in available_ids, f"{order.order.id} not usable"
            assert order.terastallize == (action >= TERA_START)
            assert battle.can_tera or not order.terastallize
            self.stats["tera" if order.terastallize else "move"] += 1
        else:
            assert order.order in battle.available_switches, "switch target not available"
            assert order.order is team_slots(battle)[action - SWITCH_START]
            self.stats["switch"] += 1
        return order


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check the action space against the local server.")
    parser.add_argument("--format", default="gen9ou",
                        help="Showdown battle format (default: gen9ou)")
    parser.add_argument("--team", type=Path,
                        help="Showdown team file for both players (default for gen9ou: teams/sample_gen9ou.txt)")
    parser.add_argument("--n-battles", type=int, default=3,
                        help="number of battles to play (default: 3)")
    args = parser.parse_args()

    if args.team is None:
        args.team = DEFAULT_TEAMS.get(args.format)
    if "randombattle" not in args.format and args.team is None:
        parser.error(f"--team is required for {args.format}")
    return args


#Entry Point
async def main():
    args = parse_args()
    common = dict(
        battle_format=args.format,
        server_configuration=LocalhostServerConfiguration,
        team=load_team(args.team) if args.team else None,
    )

    #Fresh usernames each run, so a battle left over from a crashed run can't block this one
    player = RandomMaskPlayer(unique_account("MaskTest"), **common)
    opponent = MaxBasePowerPlayer(unique_account("MaxPower"), **common)
    rejected = RejectedOrderCounter()
    player.logger.addHandler(rejected)

    print(f"Testing actions over {args.n_battles} battle(s) of {args.format}")
    await player.battle_against(opponent, n_battles=args.n_battles)

    assert player.n_finished_battles == args.n_battles
    assert not player.failures, f"Checks failed: {player.failures}"
    assert not rejected.errors, f"Showdown rejected orders: {rejected.errors}"

    print(f"Battles finished: {player.n_finished_battles}")
    print(f"Orders chosen:    {dict(player.stats)}")
    print("All chosen actions mapped to legal orders.")


if __name__ == "__main__":
    asyncio.run(main())
