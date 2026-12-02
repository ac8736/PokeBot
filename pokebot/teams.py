"""
Loading Showdown team files.
"""

from pathlib import Path

#Paths
TEAMS_DIR = Path(__file__).resolve().parent.parent / "teams"

#Team used for each format when no team file is given
DEFAULT_TEAMS = {
    "gen9ou": TEAMS_DIR / "sample_gen9ou.txt",
}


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
