"""
PokéChamp's side of a PokeBot vs PokéChamp match: logs into a local Showdown
server and accepts gen9ou challenges from our bot, one battle at a time.

This runs in PokéChamp's own environment (`uv run --project ..\\pokechamp`), never
in our .venv, so it must not import anything from pokebot: that would load our
poke-env 0.17 next to PokéChamp's bundled fork of an older poke_env.

PokéChamp plays as shipped: LLMPlayer with prompt_algo "minimax" (its default
optimized path, use_optimized_minimax=True), K=2, temperature 0.3, Ollama
backend, one battle at a time. One bug fix is applied from here, with no edit
inside ../pokechamp: tree_search_optimized prints two names it never defines
(`depth`, `evaluated_nodes`), and the NameError makes every finished search
fall back to the damage-calculator move. Defining both names in its module
lets the search result through; their values are only printed.

Around PokéChamp, without changing its decisions, this script:
    times every decision (choose_move) and every Ollama call
    retries failed or empty Ollama calls with backoff (PokéChamp's own backend
        turns any Ollama error into an empty reply and plays on silently)
    flags a battle as an error when an Ollama call still fails after its
        retries, when the server rejected our team (PokéChamp then silently
        swaps in a random team of its own), or when the team played differs
        from the team file
and appends one JSON line per battle to --out (resumable: the team cycle
continues from the line count).

Normally started by scripts/pokechamp/run_vs_pokechamp.ps1. By hand, from the
repo root (server on 8002 and Ollama running):
    uv run --project ..\\pokechamp python scripts/pokechamp/serve_pokechamp.py --username PChamp-a1b2 --opponent PokeBot-a1b2 --out results/pokechamp/serve/bc.jsonl
"""

import argparse
import asyncio
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

#PokéChamp's own modules, for the type hints only (they are imported where they are used)
if TYPE_CHECKING:
    from poke_env.environment.abstract_battle import AbstractBattle
    from poke_env.player.battle_order import BattleOrder
    from pokechamp.llm_player import LLMPlayer

#Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POKECHAMP_DIR = PROJECT_ROOT.parent / "pokechamp"
TEAMS_DIR = PROJECT_ROOT / "teams"

#Constants
BATTLE_FORMAT = "gen9ou"
PROMPT_ALGO = "minimax"  #the PokéChamp agent of the paper; local_1v1.py's CLI default "io" is a single prompt
K = 2                    #LLMPlayer's default search depth (root is depth 1, so one turn of lookahead)
TEMPERATURE = 0.3        #local_1v1.py's default --temperature
PATCH_NOTE = "patch: defined depth/evaluated_nodes to fix upstream NameError (bug fix only, no algorithm change)"
OLLAMA_RETRY_DELAYS_S = (2, 5, 15, 30)  #waits before each retry of a failed Ollama call


#Teams
def load_team(path: Path) -> str:
    """
    Read a team in Showdown export format from *path*.

    Same fix as pokebot.teams.load_team, duplicated here because this script
    can't import pokebot (see the module docstring): poke-env only understands
    gender in the name line ("Gliscor (M) @ Toxic Orb") and otherwise reads a
    separate "Gender: M" line as a Pokémon called "genderm", so it gets moved.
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


def heldout_teams() -> list[Path]:
    """The held-out team files listed in teams/splits.json (same order as pokebot.teams.team_set)."""
    splits = json.loads((TEAMS_DIR / "splits.json").read_text(encoding="utf-8"))
    return [TEAMS_DIR / name for name in splits["heldout"]]


def team_name(path: Path) -> str:
    """Short team name, e.g. "sun" for sun_gen9ou.txt (as in our evaluation JSON)."""
    return path.stem.removesuffix(f"_{BATTLE_FORMAT}")


#Stats
def summary(values: list[float]) -> dict:
    """Mean, median, 90th percentile and max of *values* (all None when empty), rounded to 0.1."""
    if not values:
        return {"mean": None, "median": None, "p90": None, "max": None}
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    return {key: round(value, 1) for key, value in
            {"mean": statistics.fmean(values), "median": statistics.median(values),
             "p90": p90, "max": ordered[-1]}.items()}


class BattleStats:
    """What one battle cost PokéChamp: decision times, Ollama calls and their times, and problems."""

    def __init__(self):
        self.decision_ms: list[float] = []
        self.calls_per_decision: list[int] = []
        self.call_ms: list[float] = []
        self.calls = 0              #get_LLM_action calls PokéChamp made (retries not counted)
        self.ollama_retries = 0     #extra attempts after a failed or empty Ollama reply
        self.ollama_failed = 0      #calls that still failed after every retry
        self.ollama_errors: list[str] = []
        self.team_rejected = False
        self.problems: list[str] = []


#PokéChamp
def build_player(args: argparse.Namespace) -> "LLMPlayer":
    """
    The PokéChamp player, built as local_1v1.py's get_llm_player builds it for
    name "pokechamp" in gen9ou offline, plus our server port and exact username.
    """
    from poke_env.ps_client.account_configuration import AccountConfiguration
    from poke_env.ps_client.server_configuration import ServerConfiguration
    from pokechamp.llm_player import LLMPlayer
    from pokechamp.prompts import state_translate2

    server = ServerConfiguration(f"localhost:{args.port}", "https://play.pokemonshowdown.com/action.php?")
    player = LLMPlayer(battle_format=BATTLE_FORMAT,
                       api_key="",
                       backend=f"ollama/{args.model}",
                       temperature=TEMPERATURE,
                       prompt_algo=PROMPT_ALGO,
                       log_dir=str(args.log_dir),
                       account_configuration=AccountConfiguration(args.username, None),
                       server_configuration=server,
                       save_replays=str(args.log_dir),
                       prompt_translate=state_translate2,
                       device=0)
    assert player.K == K and player.use_optimized_minimax, "PokéChamp's defaults changed; check the settings"
    return player


def apply_nameerror_patch():
    """Define the two names tree_search_optimized prints but never sets (see the module docstring)."""
    #PokéChamp's modules import each other in a cycle that only resolves when poke_env comes first,
    #as in local_1v1.py; importing pokechamp.llm_player first fails
    import poke_env  # noqa: F401
    import pokechamp.llm_player as llm_player

    #Display-only: they appear in its "[PERF] Optimized minimax" / MINIMAX progress line
    llm_player.depth = K
    llm_player.evaluated_nodes = 0


class Instruments:
    """
    Wraps PokéChamp's player and Ollama backend to measure and guard them,
    without changing what it decides. stats is the current battle's BattleStats.
    """

    def __init__(self, player: "LLMPlayer", logger: logging.Logger):
        import ollama

        self.player = player
        self.logger = logger
        self.stats = BattleStats()
        self._decision_calls = 0
        llm = player.llm  #also PokéChamp's value function (llm_value is the same object)

        #PokéChamp's backend declares a 300 s request timeout but never passes it to the client,
        #so a hung Ollama would block forever; give the client that timeout
        llm.client = ollama.Client(host=llm.base_url, timeout=llm.request_timeout)
        self.llm = llm
        self._chat = llm.client.chat
        llm.client.chat = self._timed_chat
        self._get_llm_action = llm.get_LLM_action
        llm.get_LLM_action = self._get_llm_action_with_retries
        self._choose_move = player.choose_move
        player.choose_move = self._timed_choose_move
        self._handle_team_rejection = player.ps_client._handle_team_rejection
        player.ps_client._handle_team_rejection = self._flag_team_rejection

    def _timed_chat(self, *args: Any, **kwargs: Any) -> Any:
        """Ollama's chat, timed; exceptions are recorded and passed on to PokéChamp's own handler."""
        start = time.perf_counter()
        try:
            response = self._chat(*args, **kwargs)
        except Exception as e:
            self.stats.ollama_errors.append(f"{type(e).__name__}: {e}"[:200])
            raise
        self.stats.call_ms.append((time.perf_counter() - start) * 1000)
        return response

    def _get_llm_action_with_retries(self, *args: Any, **kwargs: Any) -> tuple:
        """
        PokéChamp's get_LLM_action, retried with backoff while it returns its
        error signature (empty output and empty raw message), which it gives for
        any Ollama exception and for an empty reply.
        """
        self.stats.calls += 1
        self._decision_calls += 1
        result = self._get_llm_action(*args, **kwargs)
        for delay in OLLAMA_RETRY_DELAYS_S:
            output, _, raw = result
            if output or raw:
                return result
            self.stats.ollama_retries += 1
            self.logger.warning("empty/failed Ollama reply; retrying in %d s", delay)
            time.sleep(delay)
            result = self._get_llm_action(*args, **kwargs)
        output, _, raw = result
        if not output and not raw:
            self.stats.ollama_failed += 1
            self.logger.error("Ollama call failed after %d retries", len(OLLAMA_RETRY_DELAYS_S))
        return result

    def _timed_choose_move(self, battle: "AbstractBattle") -> "BattleOrder | None":
        """PokéChamp's choose_move, timed; an exception is recorded and Showdown's default move is sent."""
        self._decision_calls = 0
        start = time.perf_counter()
        try:
            return self._choose_move(battle)
        except Exception as e:
            self.stats.problems.append(f"choose_move raised {type(e).__name__}: {e}"[:200])
            self.logger.exception("PokéChamp's choose_move raised; sending the default move")
            return self.player.choose_default_move()
        finally:
            self.stats.decision_ms.append((time.perf_counter() - start) * 1000)
            self.stats.calls_per_decision.append(self._decision_calls)

    async def _flag_team_rejection(self, message: str):
        """Flag the battle, then let PokéChamp handle it as it would (it swaps in a random team)."""
        self.stats.team_rejected = True
        self.logger.error("server rejected the team: %s", message)
        await self._handle_team_rejection(message)

    def ollama_gpu_fraction(self) -> float | None:
        """Share of the loaded model in GPU memory (1.0 = fully on the GPU), from Ollama's ps."""
        try:
            for model in self.llm.client.ps().models:
                if model.model.split(":")[0] == self.llm.model.split(":")[0] and model.size:
                    return round(model.size_vram / model.size, 3)
        except Exception as e:
            self.logger.warning("ollama ps failed: %s", e)
        return None


def settings(player: "LLMPlayer", args: argparse.Namespace, pokechamp_commit: str) -> dict:
    """PokéChamp's settings as they are on the player now, for every output line."""
    llm = player.llm
    return {
        "prompt_algo": player.prompt_algo,
        "use_optimized_minimax": player.use_optimized_minimax,
        "K": player.K,
        "temperature": player.temperature,
        "model": args.model,
        "backend": player.backend,
        "num_predict": llm.max_tokens,  #Ollama's num_predict is max(max_tokens, this), so always this
        "num_ctx": llm.context_window,
        "ollama_timeout_s": llm.request_timeout,
        "max_concurrent_battles": player._max_concurrent_battles,
        "battle_format": BATTLE_FORMAT,
        "pokechamp_commit": pokechamp_commit,
        "patch": PATCH_NOTE,
    }


#Battles
def species_ids(team_text: str) -> set[str]:
    """Species ids of a team in Showdown export format, parsed by PokéChamp's poke_env."""
    from poke_env.data import to_id_str
    from poke_env.teambuilder import Teambuilder

    return {to_id_str(m.species or m.nickname) for m in Teambuilder.parse_showdown_team(team_text)}


def battle_line(battle: "AbstractBattle", team_path: Path, team_text: str, stats: BattleStats,
                instruments: Instruments, player: "LLMPlayer", args: argparse.Namespace,
                pokechamp_commit: str) -> dict:
    """The JSON line for one finished (or abandoned) battle, from PokéChamp's point of view."""
    problems = list(stats.problems)
    if stats.team_rejected:
        problems.append("server rejected the team; PokéChamp swapped in a random team")
    played = {mon.species for mon in battle.team.values()}
    if played and played != species_ids(team_text):
        problems.append(f"played team {sorted(played)} differs from {team_path.name}")
    if stats.ollama_failed:
        problems.append(f"{stats.ollama_failed} Ollama call(s) failed after retries")
    if not player.use_optimized_minimax:
        problems.append("minimax optimizer failed to initialise; PokéChamp fell back to its original tree_search")

    if not battle.finished:
        result = "unfinished"
    else:
        result = {True: "win", False: "loss", None: "tie"}[battle.won]
    decisions = len(stats.decision_ms)
    return {
        "battle_tag": battle.battle_tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "username": args.username,
        "opponent": args.opponent,
        "team": team_name(team_path),
        "result": result,
        "status": "error" if problems else "ok",
        "problems": problems,
        "turns": battle.turn,
        "decisions": decisions,
        "ms_per_decision": summary(stats.decision_ms),
        "llm_calls": stats.calls,
        "llm_calls_per_decision": round(stats.calls / decisions, 2) if decisions else None,
        "calls_per_decision_counts": {str(n): stats.calls_per_decision.count(n)
                                      for n in sorted(set(stats.calls_per_decision))},
        "ms_per_call": summary(stats.call_ms),
        "ollama_calls_timed": len(stats.call_ms),
        "ollama_retries": stats.ollama_retries,
        "ollama_failed_calls": stats.ollama_failed,
        "ollama_errors": stats.ollama_errors[:10],
        "ollama_gpu_fraction": instruments.ollama_gpu_fraction(),
        "settings": settings(player, args, pokechamp_commit),
    }


def count_lines(path: Path) -> int:
    """Non-empty lines in *path* (0 if it doesn't exist)."""
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def append_line(path: Path, record: dict):
    """Append *record* as one JSON line and flush it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


async def serve(args: argparse.Namespace, logger: logging.Logger):
    """Accept --n challenges from --opponent, one at a time, logging each battle."""
    from poke_env.concurrency import handle_threaded_coroutines
    from poke_env.teambuilder import ConstantTeambuilder

    commit = subprocess.run(["git", "-C", str(args.pokechamp_dir), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    apply_nameerror_patch()
    player = build_player(args)
    instruments = Instruments(player, logger)
    print(f"Settings: {json.dumps(settings(player, args, commit))}")

    #logged_in lives on poke_env's own event loop (another thread), so it's awaited there
    await handle_threaded_coroutines(player.ps_client.logged_in.wait())
    logger.info("logged in as %s on localhost:%d", args.username, args.port)
    if args.ready_file:
        args.ready_file.parent.mkdir(parents=True, exist_ok=True)
        args.ready_file.write_text(args.username, encoding="utf-8")

    for i in range(args.n):
        #PokéChamp's team changes every len(teams) battles while ours changes every battle,
        #so 16 battles cover every pairing of the 4 held-out teams
        done = count_lines(args.out)
        team_path = args.teams[(done // len(args.teams)) % len(args.teams)]
        team_text = load_team(team_path)
        player.update_team(team_text)
        instruments.stats = BattleStats()
        before = set(player.battles)
        logger.info("battle %d/%d: waiting for %s's challenge, team %s", i + 1, args.n, args.opponent,
                    team_path.name)
        try:
            await player.accept_challenges(args.opponent, 1, ConstantTeambuilder(team_text).yield_team())
        except Exception:
            logger.exception("accept_challenges raised")
            instruments.stats.problems.append("accept_challenges raised (see the log)")
        new = [b for tag, b in list(player.battles.items()) if tag not in before]
        if not new:
            logger.error("no battle started; waiting 15 s before accepting again")
            await asyncio.sleep(15)
            continue
        record = battle_line(new[-1], team_path, team_text, instruments.stats, instruments, player, args, commit)
        append_line(args.out, record)
        logger.info("%s: %s in %d turns, %s, %.1f LLM calls/decision, %s ms/decision (mean)", record["battle_tag"],
                    record["result"], record["turns"], record["status"], record["llm_calls_per_decision"] or 0,
                    record["ms_per_decision"]["mean"])


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags; paths are made absolute before the chdir into PokéChamp."""
    parser = argparse.ArgumentParser(description="Run PokéChamp (Ollama) and accept challenges from our bot.")
    parser.add_argument("--model", default="llama3.1:8b",
                        help="Ollama model PokéChamp runs on (default: llama3.1:8b)")
    parser.add_argument("--username", required=True,
                        help="PokéChamp's Showdown username, at most 18 characters (required)")
    parser.add_argument("--opponent", required=True,
                        help="our bot's Showdown username; only its challenges are accepted (required)")
    parser.add_argument("--n", type=int, default=100,
                        help="battles to accept in this run before exiting (default: 100)")
    parser.add_argument("--teams", type=Path, nargs="+",
                        help="team files PokéChamp cycles through (default: the held-out teams in teams/splits.json)")
    parser.add_argument("--port", type=int, default=8002,
                        help="Showdown server port on localhost (default: 8002)")
    parser.add_argument("--out", type=Path, required=True,
                        help="JSONL file to append one line per battle to (required)")
    parser.add_argument("--pokechamp-dir", type=Path, default=DEFAULT_POKECHAMP_DIR,
                        help="PokéChamp's checkout (default: ../pokechamp next to the repo)")
    parser.add_argument("--log-dir", type=Path,
                        help="PokéChamp's battle logs and replays (default: checkpoints/pokechamp/<username>)")
    parser.add_argument("--ready-file", type=Path,
                        help="file written once logged in, for the launcher to wait on (default: none)")
    args = parser.parse_args()

    if len(args.username) > 18:
        parser.error("--username: Showdown allows at most 18 characters")
    if args.n < 1:
        parser.error("--n must be at least 1")
    args.teams = [p.resolve() for p in (args.teams or heldout_teams())]
    missing = [str(p) for p in args.teams if not p.exists()]
    if missing:
        parser.error(f"--teams: not found: {', '.join(missing)}")
    args.out = args.out.resolve()
    args.pokechamp_dir = args.pokechamp_dir.resolve()
    if not (args.pokechamp_dir / "pokechamp" / "llm_player.py").exists():
        parser.error(f"--pokechamp-dir: no PokéChamp checkout at {args.pokechamp_dir}")
    args.log_dir = (args.log_dir or PROJECT_ROOT / "checkpoints" / "pokechamp" / args.username).resolve()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.ready_file = args.ready_file.resolve() if args.ready_file else None
    return args


#Entry Point
def main():
    args = parse_args()

    logger = logging.getLogger("serve_pokechamp")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(args.out.with_suffix(".log"), encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    #PokéChamp reads its data files relative to its own folder, so it must be the working directory
    os.chdir(args.pokechamp_dir)
    sys.path.insert(0, str(args.pokechamp_dir))
    asyncio.run(serve(args, logger))
    logger.info("accepted %d battles; exiting", args.n)


if __name__ == "__main__":
    main()
