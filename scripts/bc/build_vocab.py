import json
import subprocess
import sys
from pathlib import Path

from poke_env.battle import PokemonType
from poke_env.data import GenData, to_id_str

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SHOWDOWN_DIR = PROJECT_ROOT / "pokemon-showdown"
VOCAB_PATH = PROJECT_ROOT / "pokebot" / "data" / "vocab.json"

GEN = 9
SPECIAL = ["<none>", "<unknown>"]


def showdown_ids(table: str) -> list[str]:
    """Ids in one of Showdown's built data tables (Items, Abilities)."""
    script = (
        f"const t = require('./dist/data/{table.lower()}').{table};"
        "console.log(JSON.stringify(Object.keys(t)))"
    )
    result = subprocess.run(["node", "-e", script], cwd=SHOWDOWN_DIR,
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def main():
    if not (SHOWDOWN_DIR / "dist" / "data").exists():
        sys.exit("pokemon-showdown/dist/data not found. Start the server once first.")

    data = GenData.from_gen(GEN)
    pokedex_abilities = {
        to_id_str(name) for entry in data.pokedex.values()
        for name in entry.get("abilities", {}).values()
    }
    tables = {
        "species": sorted(data.pokedex),
        "moves": sorted(data.moves),
        "items": sorted(set(showdown_ids("Items"))),
        "abilities": sorted(set(showdown_ids("Abilities")) | pokedex_abilities),
        "types": sorted(t.name.lower() for t in PokemonType),
    }
    vocab = {name: SPECIAL + [i for i in ids if i not in SPECIAL] for name, ids in tables.items()}

    VOCAB_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOCAB_PATH.write_text(json.dumps(vocab, indent=0) + "\n")
    for name, ids in vocab.items():
        print(f"{name:10s} {len(ids):5d}")
    print(f"Written to {VOCAB_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
