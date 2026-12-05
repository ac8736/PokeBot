"""
Fixed move and team slot orders, shared by features.py and actions.py.

Move feature i and action i have to mean the same move, and team feature row i
and switch action i the same Pokémon, so both files get their slot order from
here.

Every order is built only from information a spectator log also has, so the
same code works in live play and when replaying logs for behavior cloning:

    Moves     sorted by move id (the server's moveset order isn't in replays)
    Our team  sorted by base species (the server reorders the team on every
              switch, and replays only show team preview order)
    Opponent  sorted by base species from team preview, with each slot filled
              once that Pokémon is revealed (until then the encoder shows only
              its previewed species). Without team preview (random battles)
              it falls back to the order they were revealed

Base species is used instead of species so formes that change mid-battle
(Zamazenta-Crowned, Ogerpon's Tera formes, ...) keep their slot. Species
clause means no two Pokémon on a team share a base species.
"""

from poke_env.battle import AbstractBattle, Move, Pokemon

#Constants
NUM_MOVE_SLOTS = 4
NUM_TEAM_SLOTS = 6


#Helpers
def species_key(pokemon: Pokemon) -> str:
    """Base species id used to order and match Pokémon, e.g. "zamazenta"."""
    try:
        return pokemon.base_species
    except KeyError:
        #Species missing from poke-env's pokedex, so fall back to the species id
        return pokemon.species


#Slot Orders
def move_slots(battle: AbstractBattle) -> list[Move | None]:
    """
    Our active Pokémon's moves sorted by move id, padded with None to 4.

    Sorting keeps a move in the same slot when another move is disabled or
    runs out of PP. If the Pokémon somehow knows more than 4 moves, only the
    first 4 by id get a slot; actions.action_to_order falls back to Showdown's
    default choice on turns that need one of the others.
    """
    pokemon = battle.active_pokemon
    moves = sorted(pokemon.moves.values(), key=lambda m: m.id) if pokemon else []
    moves = moves[:NUM_MOVE_SLOTS]
    return moves + [None] * (NUM_MOVE_SLOTS - len(moves))


def team_slots(battle: AbstractBattle) -> list[Pokemon | None]:
    """
    Our Pokémon sorted by base species, padded with None to 6.

    The active Pokémon keeps its slot, so switch action i always means the same
    Pokémon for the whole battle. Its switch action is simply never legal.
    """
    team = sorted(battle.team.values(), key=species_key)[:NUM_TEAM_SLOTS]
    return team + [None] * (NUM_TEAM_SLOTS - len(team))


def opponent_slots(battle: AbstractBattle) -> list[Pokemon | None]:
    """
    The opponent's revealed Pokémon in a fixed order, padded with None to 6.

    With team preview, every slot belongs to one previewed base species (sorted)
    and holds that Pokémon once it has been revealed, None until then. Without
    team preview it's the revealed Pokémon in the order they appeared.
    """
    revealed = list(battle.opponent_team.values())
    preview = battle.teampreview_opponent_team

    if not preview:
        slots = revealed[:NUM_TEAM_SLOTS]
        return slots + [None] * (NUM_TEAM_SLOTS - len(slots))

    by_species = {species_key(p): p for p in revealed}
    order = sorted({species_key(p) for p in preview})[:NUM_TEAM_SLOTS]
    slots = [by_species.get(key) for key in order]
    return slots + [None] * (NUM_TEAM_SLOTS - len(slots))


def opponent_preview_slots(battle: AbstractBattle) -> list[Pokemon | None]:
    """
    The opponent's team preview Pokémon in opponent_slots order, padded with None to 6.

    Team preview shows both players all 6 species before turn 1 (no sets, no
    lead), so a slot whose Pokémon hasn't come out yet still has a known
    species. All None without team preview (random battles).
    """
    by_species = {species_key(p): p for p in battle.teampreview_opponent_team}
    slots = [by_species[key] for key in sorted(by_species)][:NUM_TEAM_SLOTS]
    return slots + [None] * (NUM_TEAM_SLOTS - len(slots))
