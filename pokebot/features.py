"""
Battle encoder (v3): turns a poke-env battle into fixed-shape arrays.

v3 adds team preview: an opponent that hasn't come out yet shows its previewed
species (sets unknown, full HP) with revealed = 0, as a player sees it. In v2
those rows were all zeros.

encode_battle returns a dict of arrays. Names, items, moves and so on are
integer ids (pokebot.vocab) that the network looks up in embedding tables;
everything else is floats scaled to about [-1, 1].

    Key           Shape      Contents
    pokemon_cat   (12, 8)    ids per Pokémon: species, item, ability, Tera
                             type, then 4 move ids sorted by id
    pokemon_num   (12, 30)   numbers per Pokémon (POKEMON_NUM below)
    moves_cat     (4, 2)     our active Pokémon's move slots: move id, move type
    moves_num     (4, 10)    numbers per move slot (MOVE_NUM below)
    field_num     (49,)      weather, terrain, both sides' conditions, ...

Rows 0-5 are our team in slots.team_slots order, rows 6-11 the opponent's in
slots.opponent_slots order, so row i is the Pokémon switch action 8+i sends in.
Move slot i is slots.move_slots[i], the move actions i and 4+i use.

Only information a spectator log also has is used, so the same code encodes
live battles and replayed logs (see scripts/test_parity.py). Our own Pokémon's
item, ability and moves are the one exception: live play knows them from
|request|, a replay only knows what they revealed. Unknown values are id
UNKNOWN with their *_known flag at 0, so the network can tell the difference.
"""

import math

import numpy as np
from poke_env.battle import (
    AbstractBattle,
    Effect,
    Field,
    Move,
    MoveCategory,
    Pokemon,
    SideCondition,
    Status,
    Weather,
)
from poke_env.data import GenData

from pokebot import vocab
from pokebot.slots import (
    NUM_MOVE_SLOTS,
    NUM_TEAM_SLOTS,
    move_slots,
    opponent_preview_slots,
    opponent_slots,
    team_slots,
)

#Constants
ENCODER_VERSION = 3

MOVES_PER_POKEMON = 4
NUM_POKEMON = 2 * NUM_TEAM_SLOTS  #12

#FNT is left out since fainting has its own flag
STATUSES = [Status.BRN, Status.FRZ, Status.PAR, Status.PSN, Status.SLP, Status.TOX]
BOOSTS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
#Volatile effects worth knowing about; most only matter on the active Pokémon
EFFECTS = [Effect.SUBSTITUTE, Effect.LEECH_SEED, Effect.CONFUSION, Effect.TAUNT,
           Effect.ENCORE, Effect.SALT_CURE, Effect.YAWN, Effect.DESTINY_BOND]
PERISH = [Effect.PERISH3, Effect.PERISH2, Effect.PERISH1]

WEATHERS = [w for w in Weather if w is not Weather.UNKNOWN]
FIELDS = [f for f in Field if f is not Field.UNKNOWN]
#Side conditions and how many layers they can stack to (1 = on/off)
SIDE_CONDITIONS = {
    SideCondition.STEALTH_ROCK: 1, SideCondition.SPIKES: 3, SideCondition.TOXIC_SPIKES: 2,
    SideCondition.STICKY_WEB: 1, SideCondition.REFLECT: 1, SideCondition.LIGHT_SCREEN: 1,
    SideCondition.AURORA_VEIL: 1, SideCondition.TAILWIND: 1, SideCondition.SAFEGUARD: 1,
    SideCondition.MIST: 1,
}
CATEGORIES = [MoveCategory.PHYSICAL, MoveCategory.SPECIAL, MoveCategory.STATUS]
UNKNOWN_ITEM = GenData.UNKNOWN_ITEM

#Column names, so slices and the parity test can refer to features by name
POKEMON_CAT = ["species", "item", "ability", "tera_type"] + [f"move{i}" for i in range(MOVES_PER_POKEMON)]
POKEMON_NUM = (
    ["hp", "fainted", "active", "present", "revealed", "terastallized",
     "item_known", "ability_known", "moves_known"]
    + [f"status_{s.name.lower()}" for s in STATUSES]
    + [f"boost_{b}" for b in BOOSTS]
    + [f"effect_{e.name.lower()}" for e in EFFECTS]
)
MOVES_CAT = ["move", "type"]
MOVE_NUM = ["present", "base_power", "accuracy", "priority", "physical", "special",
            "status", "pp", "effectiveness", "stab"]
FIELD_NUM = (
    [f"weather_{w.name.lower()}" for w in WEATHERS]
    + [f"field_{f.name.lower()}" for f in FIELDS]
    + [f"our_{c.name.lower()}" for c in SIDE_CONDITIONS]
    + [f"opp_{c.name.lower()}" for c in SIDE_CONDITIONS]
    + ["our_tera_used", "opp_tera_used", "our_remaining", "opp_remaining",
       "perish", "turn", "forced_switch"]
)

SHAPES = {
    "pokemon_cat": (NUM_POKEMON, len(POKEMON_CAT)),
    "pokemon_num": (NUM_POKEMON, len(POKEMON_NUM)),
    "moves_cat": (NUM_MOVE_SLOTS, len(MOVES_CAT)),
    "moves_num": (NUM_MOVE_SLOTS, len(MOVE_NUM)),
    "field_num": (len(FIELD_NUM),),
}
DTYPES = {key: (np.int32 if key.endswith("_cat") else np.float32) for key in SHAPES}

MAX_TURN = 100  #turn is scaled by this and clipped to 1


#Helpers
def hp_percent(pokemon: Pokemon) -> int:
    """
    HP as the whole percentage a spectator sees, 0-100.

    Opponents (and our Pokémon in a replay) already come as "x/100". Our own
    Pokémon in live play have exact HP, so it's rounded the way Showdown's HP
    percentage mod rounds it (up, but never to 100 unless at full HP), which
    makes live and replayed values identical.
    """
    if pokemon.fainted or not pokemon.max_hp:
        return 0
    if pokemon.max_hp == 100:
        return pokemon.current_hp
    #Same arithmetic as Showdown (100 * hp / maxhp, not hp / maxhp * 100),
    #since the two can round differently in floating point
    percent = math.ceil(100 * pokemon.current_hp / pokemon.max_hp)
    return 99 if percent == 100 and pokemon.current_hp < pokemon.max_hp else percent


def known_moves(pokemon: Pokemon) -> list[Move]:
    """Up to 4 moves we know *pokemon* has, sorted by id."""
    return sorted(pokemon.moves.values(), key=lambda m: m.id)[:MOVES_PER_POKEMON]


def _item_id(pokemon: Pokemon) -> int:
    if pokemon.item == UNKNOWN_ITEM:
        return vocab.UNKNOWN
    return vocab.lookup("items", pokemon.item)


def _ability_id(pokemon: Pokemon) -> int:
    return vocab.lookup("abilities", pokemon.ability) if pokemon.ability else vocab.UNKNOWN


#Encoders
def _encode_pokemon(pokemon: Pokemon) -> tuple[list[int], list[float]]:
    """Ids and numbers for one Pokémon we've seen."""
    moves = known_moves(pokemon)
    move_ids = [vocab.lookup("moves", m.id) for m in moves]
    move_ids += [vocab.UNKNOWN] * (MOVES_PER_POKEMON - len(move_ids))
    tera = pokemon.tera_type.name.lower() if pokemon.tera_type else None

    cat = [
        vocab.lookup("species", pokemon.species),
        _item_id(pokemon),
        _ability_id(pokemon),
        vocab.lookup("types", tera),
    ] + move_ids

    num = [
        hp_percent(pokemon) / 100,
        float(pokemon.fainted),
        float(pokemon.active),
        1.0,  #present: this slot holds a Pokémon we've seen
        1.0,  #revealed: it has been on the field (see _encode_previewed)
        float(pokemon.is_terastallized),
        float(pokemon.item != UNKNOWN_ITEM),
        float(bool(pokemon.ability)),
        len(moves) / MOVES_PER_POKEMON,
    ]
    num += [float(pokemon.status == status) for status in STATUSES]
    num += [pokemon.boosts.get(b, 0) / 6 for b in BOOSTS]
    num += [float(effect in pokemon.effects) for effect in EFFECTS]
    return cat, num


def _encode_previewed(pokemon: Pokemon) -> tuple[list[int], list[float]]:
    """
    Ids and numbers for an opponent known only from team preview.

    Only the species is known. It hasn't been on the field, so it's at full HP
    with no status, boosts or effects.
    """
    cat = [vocab.lookup("species", pokemon.species)] + [vocab.UNKNOWN] * (len(POKEMON_CAT) - 1)
    num = [0.0] * len(POKEMON_NUM)
    num[POKEMON_NUM.index("hp")] = 1.0
    num[POKEMON_NUM.index("present")] = 1.0
    return cat, num


def _encode_move(move: Move, user: Pokemon | None, target: Pokemon | None) -> tuple[list[int], list[float]]:
    """Ids and numbers for one of our active Pokémon's move slots."""
    cat = [vocab.lookup("moves", move.id), vocab.lookup("types", move.type.name.lower())]

    accuracy = 1.0 if move.accuracy is True else float(move.accuracy)
    pp = move.current_pp / move.max_pp if move.max_pp else 0.0
    #log2 of the type multiplier against the opponent's active Pokémon, scaled
    #so 4x = 1 and 1/4x = -1. Immune (0x) counts as -1.5. Status moves get 0
    effectiveness = 0.0
    if target is not None and move.category is not MoveCategory.STATUS:
        multiplier = target.damage_multiplier(move)
        effectiveness = math.log2(multiplier) / 2 if multiplier > 0 else -1.5
    stab = float(user is not None and move.type in user.types)

    num = [1.0, move.base_power / 150, accuracy, move.priority / 5]
    num += [float(move.category is c) for c in CATEGORIES]
    num += [pp, effectiveness, stab]
    return cat, num


def _encode_side(conditions: dict) -> list[float]:
    """One side's hazards and screens, layers scaled to [0, 1]."""
    return [min(conditions.get(c, 0), layers) / layers if layers > 1 else float(c in conditions)
            for c, layers in SIDE_CONDITIONS.items()]


#Battle Encoding
def encode_battle(battle: AbstractBattle, forced_switch: bool | None = None) -> dict[str, np.ndarray]:
    """
    Encode *battle* as the arrays described in the module docstring.

    *forced_switch* says whether this decision is a forced switch (after a
    faint, U-turn, ...). Live play can leave it as None to read it from the
    server's request; a replay has no request, so the caller has to say.
    """
    if forced_switch is None:
        forced_switch = bool(battle.force_switch)
    out = {key: np.zeros(shape, dtype=DTYPES[key]) for key, shape in SHAPES.items()}

    #Unrevealed opponents show their team preview species; empty slots stay
    #all zeros (species NONE, present 0)
    slots = team_slots(battle) + opponent_slots(battle)
    preview = [None] * NUM_TEAM_SLOTS + opponent_preview_slots(battle)
    for i, (pokemon, previewed) in enumerate(zip(slots, preview)):
        if pokemon is not None:
            out["pokemon_cat"][i], out["pokemon_num"][i] = _encode_pokemon(pokemon)
        elif previewed is not None:
            out["pokemon_cat"][i], out["pokemon_num"][i] = _encode_previewed(previewed)

    user, target = battle.active_pokemon, battle.opponent_active_pokemon
    for i, move in enumerate(move_slots(battle)):
        if move is not None:
            out["moves_cat"][i], out["moves_num"][i] = _encode_move(move, user, target)

    ours = [p for p in team_slots(battle) if p is not None]
    theirs = [p for p in opponent_slots(battle) if p is not None]
    #Unrevealed opponents are still alive, so count down from the team size
    opp_team_size = len(battle.teampreview_opponent_team) or NUM_TEAM_SLOTS
    perish = [e for e in PERISH if user is not None and e in user.effects]

    field_num = [float(w in battle.weather) for w in WEATHERS]
    field_num += [float(f in battle.fields) for f in FIELDS]
    field_num += _encode_side(battle.side_conditions)
    field_num += _encode_side(battle.opponent_side_conditions)
    field_num += [
        float(any(p.is_terastallized for p in ours)),
        float(any(p.is_terastallized for p in theirs)),
        sum(not p.fainted for p in ours) / NUM_TEAM_SLOTS,
        (opp_team_size - sum(p.fainted for p in theirs)) / NUM_TEAM_SLOTS,
        (PERISH.index(perish[0]) + 1) / 3 if perish else 0.0,
        min(battle.turn / MAX_TURN, 1.0),
        float(forced_switch),
    ]
    out["field_num"][:] = field_num
    return out


def stack(observations: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack single observations into a batch: each array gets a leading batch axis."""
    return {key: np.stack([obs[key] for obs in observations]) for key in SHAPES}
