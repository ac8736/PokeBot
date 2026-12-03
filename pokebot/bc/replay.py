"""
Replaying PokéChamp battle logs through poke-env, from one player's side.

The logs are spectator logs: the public battle messages with no |request|
lines, all lowercased. poke-env's Battle can rebuild the battle from them once
they are cleaned up (see clean_log). Typical use:

    events = clean_log(text)
    info = read_info(events, battle_id)
    if battle_skip_reason(info) is None:
        for role in ("p1", "p2"):
            if side_skip_reason(info, role) is None:
                hindsight = collect_team_info(events, role)
                for event, battle in Replayer(events, info, role, hindsight):
                    ...  #battle is the state just before *event* is applied

To look like a live battle, Replayer does two things poke-env can't do from
public messages alone:

  - It creates our whole team from team preview, like the first |request| of
    a live battle does, instead of adding each Pokémon when it first switches in.
  - It fills in our team with what the hindsight pass found (moves, item,
    ability) from turn 0. The player knew their own sets the whole time; a
    live player gets them from |request|. Tera type is left out because
    poke-env doesn't read it from |request| either.
"""

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

from poke_env.battle import Battle, Pokemon
from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.data import GenData, to_id_str

#Constants
GEN = 9
ROLES = ("p1", "p2")

#Chat, UI and timer lines, which aren't battle events
NOISE_EVENTS = {
    "", "j", "J", "l", "L", "n", "N", "c", "c:", "chat", "raw", "html", "uhtml",
    "uhtmlchange", "badge", "inactive", "inactiveoff", "t:", "unlink", "hidelines",
    "error", "bigerror", "showteam",
}

#Species with Illusion. While Illusion is up, the log shows Zoroark's moves
#under another Pokémon's name, and an Illusion that's never broken leaves no
#trace in the log, so a side with one of these in team preview is skipped
ILLUSION_SPECIES = {"zoroark", "zorua"}

#Events whose 4th field is a details string ("landorus-therian, m, tera:fairy")
DETAILS_EVENTS = {"switch", "drag", "replace", "detailschange", "poke"}

#A battle that ends by forfeit or timeout before this turn is thrown out
MIN_TURNS_IF_FORFEIT = 3

MAX_MOVES = 4


#Errors
class ReplayError(Exception):
    """poke-env failed on one event of a log."""

    def __init__(self, index: int, event: list[str], cause: Exception):
        self.index = index
        self.event = event
        self.cause = cause
        line = "|".join(event)[:120]
        super().__init__(f"event {index} {line!r}: {type(cause).__name__}: {cause}")


#Proper names, to undo the logs' lowercasing where poke-env compares exact
#strings ("[from] ability: Frisk", "Sleep Talk", ...). poke-env ships no item
#table, but it only ever compares items by id
_MOVE_NAMES = {move_id: move["name"] for move_id, move in GenData.from_gen(GEN).moves.items()}
_ABILITY_NAMES = {
    to_id_str(name): name
    for entry in GenData.from_gen(GEN).pokedex.values()
    for name in entry.get("abilities", {}).values()
}


#Cleaning
def _normalize_details(details: str) -> str:
    """
    Uppercase the gender and level ("dragonite, m" -> "dragonite, M",
    "carbink, l1" -> "carbink, L1"), which poke-env rejects in lowercase, and
    drop the "-*" preview players see for formes only decided at switch-in
    ("zamazenta-*").
    """
    parts = details.split(", ")
    parts[0] = parts[0].removesuffix("-*")
    parts[1:] = [
        p.upper() if p in ("m", "f") or re.fullmatch(r"l\d+", p) else p for p in parts[1:]
    ]
    return ", ".join(parts)


def _restore_effect(effect: str) -> str:
    """
    Proper name of an effect: "move: sleep talk" -> "move: Sleep Talk",
    "ability: frisk" -> "ability: Frisk", "magic coat" -> "Magic Coat".
    Unknown names (items, "lockedmove", ...) are returned unchanged.
    """
    for prefix, names in (("move: ", _MOVE_NAMES), ("ability: ", _ABILITY_NAMES)):
        if effect.startswith(prefix):
            name = effect[len(prefix):]
            return prefix + names.get(to_id_str(name), name)
    effect_id = to_id_str(effect)
    return _MOVE_NAMES.get(effect_id) or _ABILITY_NAMES.get(effect_id) or effect


def _restore_names(event: list[str]):
    """Restore proper names in the fields poke-env compares case-sensitively, in place."""
    for i in range(3, len(event)):
        field_ = event[i]
        if field_.startswith("[from]"):
            value = field_[len("[from]"):]
            space = " " if value.startswith(" ") else ""
            event[i] = "[from]" + space + _restore_effect(value.strip())
        elif field_.startswith(("move: ", "ability: ")):
            event[i] = _restore_effect(field_)

    if len(event) > 3:
        if event[1] == "-ability":
            event[3] = _ABILITY_NAMES.get(to_id_str(event[3]), event[3])
        elif event[1] == "-start" and event[3] == "mimic":
            event[3] = "Mimic"


def clean_log(text: str) -> list[list[str]]:
    """
    Split a log into events (lists of "|"-separated fields) ready for
    Battle.parse_message: noise lines dropped, genders and levels uppercased,
    and proper names restored where poke-env needs them.

    Everything else stays lowercase. poke-env reads names through to_id_str,
    and some parsers break on restored spacing ("Sunny Day" isn't a weather,
    "sunnyday" is).
    """
    events = []
    for line in text.split("\n"):
        if not line.startswith("|"):
            continue  #Continuation lines of multi-line chat messages
        event = line.split("|")
        if len(event) < 2 or event[1] in NOISE_EVENTS:
            continue
        if event[1] in DETAILS_EVENTS and len(event) > 3:
            event[3] = _normalize_details(event[3])
        _restore_names(event)
        events.append(event)
    return events


#Battle Info
@dataclass
class BattleInfo:
    """What the header and ending of a log say about the battle."""

    battle_id: str
    players: dict[str, str] = field(default_factory=dict)  #role -> username
    ratings: dict[str, int | None] = field(default_factory=dict)  #role -> ladder rating
    winner: str | None = None  #role, None if no winner was found
    tie: bool = False
    turns: int = 0
    end_reason: str = "normal"  #"normal", "forfeit" or "inactivity"
    rated: bool = False  #ladder battle (|rated|), not a challenge
    preview: dict[str, list[str]] = field(default_factory=dict)  #role -> details from |poke|
    illusion_roles: set[str] = field(default_factory=set)  #sides that may have used Illusion
    shared_nicknames: bool = False  #two different Pokémon of one side switched in under one name


def read_info(events: list[list[str]], battle_id: str = "") -> BattleInfo:
    """Read players, ratings, outcome, length and team preview from *events*."""
    info = BattleInfo(battle_id, preview={role: [] for role in ROLES})
    winner_name = None
    species_by_ident: dict[str, set[str]] = {}  #"p1: nickname" -> base species seen
    for event in events:
        kind = event[1]
        if kind == "player" and len(event) >= 4 and event[3]:
            info.players[event[2]] = event[3]
            rating = event[5] if len(event) > 5 else ""
            info.ratings[event[2]] = int(rating) if rating.isdigit() else None
        elif kind == "poke":
            info.preview[event[2]].append(event[3])
        elif kind == "turn":
            info.turns = max(info.turns, int(event[2]))
        elif kind == "win":
            winner_name = event[2]
        elif kind == "tie":
            info.tie = True
        elif kind == "rated":
            info.rated = True
        elif kind == "replace":
            info.illusion_roles.add(event[2][:2])
        elif kind in ("switch", "drag"):
            ident = position_name(event[2])[1]
            species_by_ident.setdefault(ident, set()).add(species_id(event[3]))
        elif kind == "-message" and len(event) > 2:
            if event[2].endswith(" forfeited."):
                info.end_reason = "forfeit"
            elif event[2].endswith(" lost due to inactivity."):
                info.end_reason = "inactivity"

    for role, name in info.players.items():
        if name == winner_name:
            info.winner = role
    for role, team in info.preview.items():
        if any(species_id(details) in ILLUSION_SPECIES for details in team):
            info.illusion_roles.add(role)
    info.shared_nicknames = any(len(species) > 1 for species in species_by_ident.values())
    return info


def battle_skip_reason(info: BattleInfo) -> str | None:
    """Why the whole battle should be skipped, or None to keep it."""
    if set(info.players) != set(ROLES):
        return "missing_player"
    if info.tie:
        return "tie"
    if info.winner is None:
        return "no_winner"
    if info.end_reason != "normal" and info.turns < MIN_TURNS_IF_FORFEIT:
        return "early_" + info.end_reason
    if any(len(info.preview[role]) != 6 for role in ROLES):
        return "no_full_preview"
    #Slots are ordered by species, so they have to be unique (no species clause)
    if any(len({species_id(d) for d in info.preview[role]}) != 6 for role in ROLES):
        return "duplicate_species"
    #poke-env keys Pokémon by nickname, so it can't tell them apart
    if info.shared_nicknames:
        return "shared_nickname"
    return None


def side_skip_reason(info: BattleInfo, role: str) -> str | None:
    """Why one side's trajectory should be skipped, or None to keep it."""
    #Our own Illusion would corrupt the hindsight team (see ILLUSION_SPECIES).
    #The opponent's is fine: live play sees exactly the same messages
    if role in info.illusion_roles:
        return "own_illusion"
    return None


#Hindsight Team
@dataclass
class PokemonInfo:
    """Everything one Pokémon revealed over the whole battle."""

    species: str
    details: str  #from its first switch-in if it had one, else from team preview
    ident: str | None = None  #"p1: nickname", None if it never switched in
    move_counts: Counter = field(default_factory=Counter)  #move id -> times used
    item: str | None = None
    ability: str | None = None
    tera_type: str | None = None

    @property
    def moves(self) -> list[str]:
        """Up to 4 moves, most used first."""
        return [m for m, _ in self.move_counts.most_common(MAX_MOVES)]


def species_id(details_or_species: str) -> str:
    """Base species id from a details string or species name ("landorus-therian, M" -> "landorus")."""
    species = to_id_str(details_or_species.split(", ")[0])
    entry = GenData.from_gen(GEN).pokedex.get(species)
    return to_id_str(entry["baseSpecies"]) if entry else species


def position_name(ident: str) -> tuple[str, str]:
    """"p1a: amy rose" -> ("p1a", "p1: amy rose")."""
    position, _, name = ident.partition(": ")
    return position, f"{position[:2]}: {name}"


def tag_value(event: list[str], prefix: str) -> str | None:
    """Value of the first "[prefix] value" field of *event*, e.g. tag_value(e, "[from]")."""
    for part in event[2:]:
        if part.startswith(prefix):
            return part[len(prefix):].strip()
    return None


def collect_team_info(events: list[list[str]], role: str) -> dict[str, PokemonInfo]:
    """
    Scan the whole log for what *role*'s Pokémon revealed, keyed by base species.

    Moves: every |move| without a [from] tag (so not Sleep Talk's or Magic
    Bounce's calls) and not while transformed. Ability: the first one revealed.

    Item: the first one revealed, unless the Pokémon's item changed hands
    first. When an item moves (Trick, Switcheroo, Thief, Covet, Bestow,
    Magician, Pickpocket), the item the opponent receives from us is our
    original, and anything our Pokémon reveals after receiving an item isn't.
    """
    team: dict[str, PokemonInfo] = {}
    species_of: dict[str, str] = {}  #"p1: nickname" -> base species
    active: dict[str, str] = {}  #position -> "p1: nickname"
    transformed: set[str] = set()
    received_item: set[str] = set()  #base species that got an item from someone

    def set_item(pokemon: PokemonInfo | None, item: str):
        """Record *pokemon*'s original item, unless it's known or was replaced."""
        if pokemon is not None and pokemon.item is None and pokemon.species not in received_item:
            pokemon.item = to_id_str(item)

    def mon(ident: str) -> PokemonInfo | None:
        """The PokemonInfo for an "p1a: name" ident of our side, if known."""
        if not ident.startswith(role):
            return None
        species = species_of.get(position_name(ident)[1])
        return team.get(species) if species else None

    for details in [e[3] for e in events if e[1] == "poke" and e[2] == role]:
        species = species_id(details)
        team[species] = PokemonInfo(species, details)

    for event in events:
        kind = event[1]
        if kind in ("switch", "drag", "replace") and event[2].startswith(role):
            position, name = position_name(event[2])
            transformed.discard(active.get(position))
            active[position] = name
            species = species_id(event[3])
            species_of[name] = species
            known = team.setdefault(species, PokemonInfo(species, event[3]))
            if known.ident is None:
                known.ident = name
                known.details = event[3]

        elif kind == "-transform" and event[2].startswith(role):
            transformed.add(position_name(event[2])[1])

        elif kind == "move" and len(event) > 3:
            pokemon = mon(event[2])
            move_id = to_id_str(event[3])
            if (pokemon is not None and tag_value(event, "[from]") is None
                    and move_id != "struggle"
                    and position_name(event[2])[1] not in transformed):
                pokemon.move_counts[move_id] += 1

        elif kind == "-terastallize" and len(event) > 3:
            pokemon = mon(event[2])
            if pokemon is not None:
                pokemon.tera_type = to_id_str(event[3])

        elif kind == "-item" and len(event) > 3 and _item_changed_hands(event):
            pokemon = mon(event[2])
            if pokemon is not None:
                #Ours received it, so whatever it shows from now on isn't its own
                received_item.add(pokemon.species)
            else:
                #The opponent received it from us: [of] names the giver, or for
                #Trick/Switcheroo it's our active Pokémon
                giver = tag_value(event, "[of]") or next((n for p, n in active.items() if p.startswith(role)), "")
                set_item(mon(giver) if giver.startswith(role) else None, event[3])

        elif kind in ("-item", "-enditem") and len(event) > 3:
            set_item(mon(event[2]), event[3])

        elif kind == "-ability" and len(event) > 3:
            source = tag_value(event, "[from]") or ""
            #Trace: the subject's own ability is Trace, it copied event[3]
            ability = "trace" if source.lower() == "ability: trace" else to_id_str(event[3])
            pokemon = mon(event[2])
            if pokemon is not None and pokemon.ability is None:
                pokemon.ability = ability

        #"[from] item: x|[of] p1a: y" and "[from] ability: x|[of] p1a: y" reveal
        #y's item or ability (Rocky Helmet, Rough Skin, Frisk, ...). Without
        #[of] they belong to the event's subject (Leftovers, Poison Heal, ...).
        #-ability is left out: with Trace, [of] is the Pokémon that was copied
        source = tag_value(event, "[from]")
        if source and kind not in ("-ability", "move") and len(event) > 2:
            owner = tag_value(event, "[of]") or event[2]
            pokemon = mon(owner) if ": " in owner else None
            if pokemon is not None:
                if source.startswith("item: "):
                    set_item(pokemon, source[6:])
                elif source.startswith("ability: ") and pokemon.ability is None:
                    pokemon.ability = to_id_str(source[9:])

    return team


#Sources of an -item line that mean the item changed hands
_ITEM_TRANSFERS = {"move: trick", "move: switcheroo", "move: thief", "move: covet",
                   "move: bestow", "ability: magician", "ability: pickpocket"}


def _item_changed_hands(event: list[str]) -> bool:
    """Whether an -item event is one Pokémon receiving another's item."""
    return (tag_value(event, "[from]") or "").lower() in _ITEM_TRANSFERS


#Replaying
class _ListHandler(logging.Handler):
    """Keeps the messages poke-env logs at WARNING or above."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class Replayer:
    """
    Steps through a cleaned log from *role*'s side, updating a poke-env Battle.

    Iterating yields (event, battle) with *battle* as it was just **before**
    *event*, so a caller can snapshot the state at a decision point and then
    let the event happen. Raises ReplayError if poke-env fails on an event.
    """

    def __init__(
        self,
        events: list[list[str]],
        info: BattleInfo,
        role: str,
        hindsight: dict[str, PokemonInfo] | None = None,
    ):
        self.events = events
        self.info = info
        self.role = role
        self.hindsight = hindsight

        #A private logger, so warnings from this battle are collected per replay
        self.logger = logging.Logger(f"replay-{info.battle_id}-{role}")
        self._warnings = _ListHandler()
        self.logger.addHandler(self._warnings)

        self.battle = Battle(
            f"battle-gen9ou-{info.battle_id}",
            info.players[role],
            self.logger,
            save_replays=False,
            gen=GEN,
        )
        self.battle.player_role = role
        self._team_created = False

    @property
    def warnings(self) -> list[str]:
        """Warnings poke-env logged during the replay."""
        return self._warnings.messages

    def __iter__(self):
        for index, event in enumerate(self.events):
            yield event, self.battle
            self._apply(index, event)

    def run(self) -> AbstractBattle:
        """Replay every event and return the finished battle."""
        for _ in self:
            pass
        return self.battle

    def _apply(self, index: int, event: list[str]):
        try:
            #Our team exists from team preview on in a live battle
            if not self._team_created and event[1] in ("teampreview", "start", "switch"):
                self._create_team()
            if event[1] == "win":
                #Battle doesn't handle |win| itself (poke-env's Player does)
                self.battle.won_by(event[2])
            elif event[1] == "tie":
                self.battle.tied()
            else:
                self.battle.parse_message(event)
        except Exception as e:
            raise ReplayError(index, event, e) from e

    def _create_team(self):
        """
        Add all 6 of our Pokémon from team preview, filled in from hindsight.

        Each is added under the identifier its switch-ins use ("p1: nickname"),
        so poke-env finds it by exact key all battle. Going through
        get_pokemon instead would use its fuzzy species matching, which mixes
        up species like Porygon and Porygon-Z. A Pokémon that never switches in
        is never named in the log, so its species name is used.
        """
        self._team_created = True
        hindsight = self.hindsight or {}
        for preview_details in self.info.preview[self.role]:
            known = hindsight.get(species_id(preview_details))
            details = known.details if known else preview_details
            ident = known.ident if known and known.ident else f"{self.role}: {details.split(', ')[0]}"
            pokemon = Pokemon(details=details, name=ident[4:], gen=GEN)
            #Full HP until a message says otherwise, as a live team starts
            pokemon.set_hp("100/100")
            self.battle.team[ident] = pokemon

            if known is None:
                continue
            for move_id in known.moves:
                #No public API adds a known move without using it
                pokemon._add_move(move_id)
            if known.item:
                pokemon.item = known.item
            if known.ability:
                pokemon.ability = known.ability
