from dataclasses import dataclass, field

import numpy as np
from poke_env.battle import AbstractBattle
from poke_env.data import to_id_str

from pokebot.actions import NUM_ACTIONS, SWITCH_START, TERA_START, action_name
from pokebot.bc.replay import BattleInfo, PokemonInfo, Replayer, position_name, tag_value
from pokebot.features import encode_battle
from pokebot.slots import move_slots, team_slots


KINDS = ["move", "tera", "switch", "forced_switch"]  #index = stored kind code
SKIP_REASONS = ["cant", "no_action", "locked", "struggle", "unknown_label", "not_in_mask"]

@dataclass
class Decision:
    """One decision found in the log, before the battle state is known."""

    index: int
    kind: str
    target: str
    turn: int


@dataclass
class Example:
    """One training example."""

    obs: dict[str, np.ndarray]
    mask: np.ndarray
    action: int
    kind: str
    turn: int
    index: int
    note: str = ""


@dataclass
class SideResult:
    """Everything extracted from one side of one battle."""

    examples: list[Example] = field(default_factory=list)
    skips: dict[str, int] = field(default_factory=lambda: dict.fromkeys(SKIP_REASONS, 0))


def find_decisions(events: list[list[str]], role: str) -> tuple[list[Decision], dict[str, int]]:
    """
    Every decision *role* made, from the log alone, plus skipped ones by reason.

    See the module docstring for the rules.
    """
    decisions: list[Decision] = []
    skips = dict.fromkeys(SKIP_REASONS, 0)
    ours = lambda ident: ident.startswith(role)

    turn = 0
    turn_start = None
    acted = False
    any_move = False
    tera = False

    for i, event in enumerate(events):
        kind = event[1]
        if kind == "turn":
            if turn_start is not None and not acted:
                skips["no_action"] += 1
            turn, turn_start = int(event[2]), i + 1
            acted = any_move = tera = False
            continue
        if turn_start is None or len(event) < 3:
            continue

        if kind == "-terastallize" and ours(event[2]):
            tera = True

        elif kind == "cant" and ours(event[2]) and not acted:
            acted = True
            skips["cant"] += 1

        elif kind == "move":
            source = tag_value(event, "[from]")
            if ours(event[2]) and not acted and source is not None and source.lower() == "lockedmove":
                acted = True
                skips["locked"] += 1
            elif ours(event[2]) and not acted and source is None:
                acted = True
                move_id = to_id_str(event[3])
                if move_id == "struggle":
                    skips["struggle"] += 1
                else:
                    decisions.append(Decision(turn_start, "tera" if tera else "move", move_id, turn))
            any_move = True

        elif kind == "switch" and ours(event[2]):
            target = position_name(event[2])[1]
            if not acted and not any_move:
                acted = True
                decisions.append(Decision(turn_start, "switch", target, turn))
            else:
                decisions.append(Decision(i, "forced_switch", target, turn))

    return decisions, skips


def replay_mask(battle: AbstractBattle, forced: bool) -> np.ndarray:
    """Approximate legal actions from a replayed battle (see module docstring)."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    if not forced:
        tera_ok = not any(p.is_terastallized for p in battle.team.values())
        for i, move in enumerate(move_slots(battle)):
            if move is not None:
                mask[i] = True
                mask[TERA_START + i] = tera_ok
    for i, pokemon in enumerate(team_slots(battle)):
        if pokemon is not None and not pokemon.fainted and not pokemon.active:
            mask[SWITCH_START + i] = True
    return mask


def label(battle: AbstractBattle, decision: Decision) -> int | None:
    """The action number for *decision* in *battle*'s slots, None if it has none."""
    if decision.kind in ("move", "tera"):
        offset = TERA_START if decision.kind == "tera" else 0
        for i, move in enumerate(move_slots(battle)):
            if move is not None and move.id == decision.target:
                return offset + i
        return None

    pokemon = battle.team.get(decision.target)
    for i, slot in enumerate(team_slots(battle)):
        if slot is not None and slot is pokemon:
            return SWITCH_START + i
    return None


def extract_side(
    events: list[list[str]],
    info: BattleInfo,
    role: str,
    hindsight: dict[str, PokemonInfo],
    describe: bool = False,
) -> SideResult:
    """
    Replay one side of a battle and build an Example at each of its decisions.
    With *describe*, each example gets a readable note (for spot checks).

    Raises ReplayError (from pokebot.bc.replay) if poke-env fails on the log.
    """
    decisions, skips = find_decisions(events, role)
    result = SideResult(skips=skips)
    by_index: dict[int, list[Decision]] = {}
    for decision in decisions:
        by_index.setdefault(decision.index, []).append(decision)

    for index, (_, battle) in enumerate(Replayer(events, info, role, hindsight)):
        for decision in by_index.get(index, []):
            forced = decision.kind == "forced_switch"
            action = label(battle, decision)
            if action is None:
                result.skips["unknown_label"] += 1
                continue
            mask = replay_mask(battle, forced)
            if not mask[action]:
                result.skips["not_in_mask"] += 1
                continue
            obs = encode_battle(battle, forced_switch=forced)
            note = ""
            if describe:
                legal = ", ".join(action_name(battle, a) for a in np.flatnonzero(mask))
                note = f"{action_name(battle, action)}   (legal: {legal})"
            result.examples.append(Example(obs, mask, action, decision.kind, decision.turn, index, note))
    return result
