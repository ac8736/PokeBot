"""
Loading Showdown team files, the train / held-out team split, and checking
teams with the pinned Showdown server's validator.
"""

import json
import shutil
import subprocess
from pathlib import Path

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEAMS_DIR = PROJECT_ROOT / "teams"
SPLITS_FILE = TEAMS_DIR / "splits.json"
SHOWDOWN_DIR = PROJECT_ROOT / "pokemon-showdown"

#Team used for each format when no team file is given
DEFAULT_TEAMS = {
    "gen9ou": TEAMS_DIR / "sample_gen9ou.txt",
}

#The four teams bc_play.py has always used by default; kept fixed so adding teams changes no old command
ORIGINAL_TEAMS = [TEAMS_DIR / name for name in ("balance_gen9ou.txt", "bulky_offense_gen9ou.txt",
                                                "sample_gen9ou.txt", "weather_screens_gen9ou.txt")]

#Team sets team_set() accepts: the two splits in splits.json, and both together
TEAM_SETS = ("train", "heldout", "all")


#Teams
def load_team(path: Path) -> str:
    """
    Read a team in Showdown export format from *path*.

    Some exports put gender on its own line ("Gender: M"), but poke-env only
    understands it in the name line ("Gliscor (M) @ Toxic Orb") and otherwise
    reads "Gender: M" as a Pokémon called "genderm", so it gets moved there.
    """
    pokemon_blocks = []
    #utf-8-sig also strips the invisible marker Notepad can add at the start
    for block in path.read_text(encoding="utf-8-sig").strip().split("\n\n"):
        lines = block.strip().splitlines()
        gender_lines = [line for line in lines if line.startswith("Gender: ")]
        if gender_lines:
            lines.remove(gender_lines[0])
            gender = gender_lines[0].removeprefix("Gender: ").strip()
            name, at, item = lines[0].partition(" @ ")
            lines[0] = f"{name} ({gender}){at}{item}"
        pokemon_blocks.append("\n".join(lines))
    return "\n\n".join(pokemon_blocks)


def team_set(name: str) -> list[Path]:
    """
    The team files of one team set, as listed in teams/splits.json.

    Parameters
    ----------
    name : str
        "train", "heldout", or "all" (train then heldout).

    Returns
    -------
    list[Path]
        Absolute paths of the team files, in the order splits.json gives them.

    Raises
    ------
    ValueError
        If *name* is not a known team set, or splits.json lacks it.
    FileNotFoundError
        If splits.json or a team file it lists does not exist.
    """
    if name not in TEAM_SETS:
        raise ValueError(f"unknown team set {name!r}; choose from {', '.join(TEAM_SETS)}")
    if not SPLITS_FILE.exists():
        raise FileNotFoundError(f"team splits file not found: {SPLITS_FILE}")
    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    names = ["train", "heldout"] if name == "all" else [name]
    missing_keys = [n for n in names if n not in splits]
    if missing_keys:
        raise ValueError(f"{SPLITS_FILE.name} has no {', '.join(missing_keys)} list")
    paths = [TEAMS_DIR / file for n in names for file in splits[n]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"team set {name!r} lists files missing from {TEAMS_DIR}: {', '.join(missing)}")
    return paths


def validate_team(path: Path, battle_format: str = "gen9ou") -> list[str]:
    """
    Check a team with the pinned server's validator (`pokemon-showdown validate-team`).

    The text checked is what load_team() returns, i.e. what the bots play.

    Parameters
    ----------
    path : Path
        Team file in Showdown export format.
    battle_format : str
        Showdown format ID (default: "gen9ou").

    Returns
    -------
    list[str]
        The validator's complaints; empty when the team is legal.
    """
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node is not on PATH; the Showdown validator needs Node.js")
    result = subprocess.run([node, "pokemon-showdown", "validate-team", battle_format], input=load_team(path),
                            cwd=SHOWDOWN_DIR, capture_output=True, text=True, encoding="utf-8", timeout=120)
    if result.returncode == 0:
        return []
    #Exit code 1 with the problems on stderr means an illegal team; anything else is a broken validator
    errors = result.stderr.strip().splitlines()
    if result.returncode != 1 or not errors:
        raise RuntimeError(f"validator failed on {path.name} (exit code {result.returncode}): "
                           f"{result.stderr.strip() or result.stdout.strip()}")
    return errors
