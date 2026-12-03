"""
Integer ids for species, moves, items, abilities and types, for embeddings.

The tables live in pokebot/data/vocab.json (built by scripts/bc/build_vocab.py
and committed, so ids never change under a trained network). In every table:

    0   NONE      nothing there: no item, empty move slot, no Tera type yet
    1   UNKNOWN   something is there but we don't know what (an opponent's
                  unrevealed item), or a name missing from the table
"""

import json
from pathlib import Path

from poke_env.data import to_id_str

#Paths
VOCAB_PATH = Path(__file__).resolve().parent / "data" / "vocab.json"

#Constants
NONE = 0
UNKNOWN = 1

_TABLES: dict[str, list[str]] = json.loads(VOCAB_PATH.read_text())
_INDEX: dict[str, dict[str, int]] = {
    name: {key: i for i, key in enumerate(keys)} for name, keys in _TABLES.items()
}

#Size of each table, for nn.Embedding
SIZES: dict[str, int] = {name: len(keys) for name, keys in _TABLES.items()}


#Lookups
def lookup(table: str, name: str | None) -> int:
    """
    Id of *name* in *table* ("species", "moves", "items", "abilities", "types").

    None or "" gives NONE. Names are compared as Showdown ids, so "Heavy-Duty
    Boots" and "heavydutyboots" are the same. A name the table doesn't have
    gives UNKNOWN.
    """
    if not name:
        return NONE
    return _INDEX[table].get(to_id_str(name), UNKNOWN)


def name_of(table: str, index: int) -> str:
    """The name behind an id, for debugging."""
    return _TABLES[table][index]
