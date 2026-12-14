"""
PokeBot vs PokéChamp: our side. Challenges PokéChamp (scripts/pokechamp/serve_pokechamp.py,
running in its own environment) to gen9ou battles on a local Showdown server,
one at a time, and appends one JSON line per battle to
results/pokechamp/<agent-name>.jsonl:

    {"agent", "checkpoint", "mode", "our_team", "opp_team",
     "result": "win" | "loss" | "tie" | "timeout" | "error", "turns",
     "our_ms_per_decision", "pokechamp_ms_per_decision", "pokechamp_settings",
     "model", "gpu", "timestamp"}

Teams: ours cycles through the held-out teams battle by battle, PokéChamp's
every 4 battles, so every 16 battles play all 16 pairings. opp_team is read
from the team preview, so it is what PokéChamp really played.

PokéChamp's timing and settings come from its own per-battle log (--pokechamp-log),
matched by battle tag. A battle still running after --timeout-min is forfeited
and logged as "timeout". "error" covers battles PokéChamp's side flagged (an
Ollama call that failed after retries, a rejected or swapped team) and anything
that went wrong here. Both are counted but left out of the win rate. The run
never stops on a bad battle; it resumes from the line count, stops at --n, and
starts no new battle after --until. Windows is kept awake while it runs.

Normally started by scripts/pokechamp/run_vs_pokechamp.ps1, which starts
PokéChamp's side first. By hand (server on 8002, PokéChamp already accepting):
    .venv\\Scripts\\python.exe scripts/vs_pokechamp.py --checkpoint models/bc/bc-best/best.pt --agent-name bc --pokechamp-user PChamp-a1b2 --username PokeBot-a1b2
"""

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
from collections.abc import Coroutine, Iterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import torch
from poke_env import AccountConfiguration, LocalhostServerConfiguration, ServerConfiguration
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "pokechamp"

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.accounts import unique_account  # noqa: E402
from pokebot.model import load_checkpoint  # noqa: E402
from pokebot.player import PokeBotPlayer  # noqa: E402
from pokebot.teams import load_team, team_set  # noqa: E402

#Constants
BATTLE_FORMAT = "gen9ou"
ACCEPT_WAIT_S = 180        #how long to wait for PokéChamp to accept a challenge before retrying
RETRY_WAIT_S = 30          #pause after a challenge that wasn't accepted, or a failure before a battle began
FORFEIT_WAIT_S = 60        #how long a forfeited battle may take to close
SERVE_LOG_WAIT_S = 180     #how long to wait for PokéChamp's line for a finished battle
POLL_S = 1.0
MIN_PREVIEW_MATCH = 4      #team-preview species that must match a team file to name PokéChamp's team

#Windows SetThreadExecutionState flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


#Helpers
@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Keep Windows from sleeping while the run goes (restored on exit); a no-op elsewhere. Same as ppo_train's."""
    if sys.platform != "win32":
        yield
        return
    import ctypes
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def deadline_from(until: str | None) -> datetime | None:
    """The next local time *until* ("HH:MM"): today if still ahead, else tomorrow. None without --until."""
    if until is None:
        return None
    hour, minute = (int(part) for part in until.split(":"))
    now = datetime.now()
    deadline = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return deadline if deadline > now else deadline + timedelta(days=1)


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


def team_name(path: Path) -> str:
    """Short team name, e.g. "sun" for sun_gen9ou.txt (as in our evaluation JSON)."""
    return path.stem.removesuffix(f"_{BATTLE_FORMAT}")


def gpu_name() -> str:
    """The GPU Ollama runs PokéChamp on (this machine's CUDA device), or "none"."""
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"


def server_configuration(port: int) -> ServerConfiguration:
    """Localhost Showdown on *port*."""
    return ServerConfiguration(f"ws://localhost:{port}/showdown/websocket",
                               LocalhostServerConfiguration.authentication_url)


#PokéChamp's side
def find_serve_line(path: Path, battle_tag: str) -> dict | None:
    """PokéChamp's line for *battle_tag* in its log, or None if it isn't there (yet)."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if battle_tag in line:
            with contextlib.suppress(json.JSONDecodeError):
                record = json.loads(line)
                if record.get("battle_tag") == battle_tag:
                    return record
    return None


async def wait_for_serve_line(path: Path, battle_tag: str, wait_s: float) -> dict | None:
    """Poll PokéChamp's log for *battle_tag* for up to *wait_s* seconds."""
    end = time.monotonic() + wait_s
    while True:
        record = find_serve_line(path, battle_tag)
        if record is not None or time.monotonic() > end:
            return record
        await asyncio.sleep(2)


def identify_team(species: set[str], teams: dict[str, set[str]]) -> str | None:
    """The team whose species best match *species* (at least MIN_PREVIEW_MATCH shared), or None."""
    if not species:
        return None
    name, shared = max(((name, len(species & ids)) for name, ids in teams.items()), key=lambda t: t[1])
    return name if shared >= MIN_PREVIEW_MATCH else None


#Battles
async def on_poke_loop(player: PokeBotPlayer, coro: Coroutine) -> Any:
    """Run *coro* on poke-env's own event loop (where the websocket lives) and wait for it."""
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, player.ps_client.loop))


async def play_one(player: PokeBotPlayer, args: argparse.Namespace, our_path: Path,
                   teams: dict[str, set[str]]) -> dict | None:
    """
    Challenge PokéChamp once and see the battle through.

    Returns the JSON line, or None if no battle started (not accepted in time),
    so nothing is logged and the caller tries again.
    """
    player.update_team(load_team(our_path))
    before = set(player.battles)
    decisions_before = len(player.decision_times_ms)

    await on_poke_loop(player, player.ps_client.challenge(args.pokechamp_user, BATTLE_FORMAT, player.next_team))
    battle = None
    end = time.monotonic() + ACCEPT_WAIT_S
    while battle is None and time.monotonic() < end:
        await asyncio.sleep(POLL_S)
        new = [b for tag, b in list(player.battles.items()) if tag not in before]
        battle = new[-1] if new else None
    if battle is None:
        await on_poke_loop(player, player.ps_client.send_message(f"/cancelchallenge {args.pokechamp_user}"))
        print(f"  {args.pokechamp_user} didn't accept within {ACCEPT_WAIT_S} s; retrying in {RETRY_WAIT_S} s")
        return None

    #The battle runs on poke-env's thread; watch it from here and forfeit it if it runs too long
    print(f"  {battle.battle_tag} started", flush=True)
    started = time.monotonic()
    timed_out = False
    while not battle.finished:
        if time.monotonic() - started > args.timeout_min * 60:
            timed_out = True
            print(f"  still running after {args.timeout_min} min; forfeiting", flush=True)
            await on_poke_loop(player, player.ps_client.send_message("/forfeit", room=battle.battle_tag))
            close_by = time.monotonic() + FORFEIT_WAIT_S
            while not battle.finished and time.monotonic() < close_by:
                await asyncio.sleep(POLL_S)
            break
        await asyncio.sleep(POLL_S)

    #After a forfeit PokéChamp first finishes the search it's in (a minute or more), then logs the battle
    serve = await wait_for_serve_line(args.pokechamp_log, battle.battle_tag, SERVE_LOG_WAIT_S)
    opp_species = {to_id_str(mon.species) for mon in battle.teampreview_opponent_team}
    opp_team = identify_team(opp_species, teams) or (serve or {}).get("team") or "unknown"

    if timed_out:
        result = "timeout"
    elif serve is None:
        print(f"  no line from PokéChamp for {battle.battle_tag} in {args.pokechamp_log.name}; logging an error")
        result = "error"
    elif serve.get("status") != "ok":
        print(f"  PokéChamp flagged this battle: {'; '.join(serve.get('problems', []))}")
        result = "error"
    elif not battle.finished:
        result = "error"
    else:
        result = {True: "win", False: "loss", None: "tie"}[battle.won]

    our_ms = player.decision_times_ms[decisions_before:]
    settings = (serve or {}).get("settings")
    return {
        "agent": args.agent_name,
        "checkpoint": args.checkpoint_label,
        "mode": "sampled" if args.sample else "greedy",
        "our_team": team_name(our_path),
        "opp_team": opp_team,
        "result": result,
        "turns": battle.turn,
        "our_ms_per_decision": round(sum(our_ms) / len(our_ms), 2) if our_ms else None,
        "pokechamp_ms_per_decision": (serve or {}).get("ms_per_decision", {}).get("mean"),
        "pokechamp_settings": settings,
        "model": (settings or {}).get("model", args.model),
        "gpu": args.gpu,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


async def run(args: argparse.Namespace):
    """Play battles until --n lines exist or --until passes, never stopping on a bad battle."""
    heldout = team_set("heldout")
    teams = {team_name(p): {to_id_str(m.species or m.nickname) for m in Teambuilder.parse_showdown_team(load_team(p))}
             for p in heldout}
    net, _ = load_checkpoint(args.checkpoint, args.device)
    player = PokeBotPlayer(AccountConfiguration(args.username, None), net=net, greedy=not args.sample,
                           battle_format=BATTLE_FORMAT, server_configuration=server_configuration(args.port),
                           team=load_team(heldout[0]), max_concurrent_battles=1)
    deadline = deadline_from(args.until)
    #Challenging before the login completes fails; logged_in lives on poke-env's loop
    await on_poke_loop(player, player.ps_client.logged_in.wait())
    print(f"{args.agent_name}: {args.checkpoint_label} ({'sampled' if args.sample else 'greedy'}, {args.device}) "
          f"as {args.username} vs {args.pokechamp_user} on localhost:{args.port}")
    print(f"Writing {args.out}; target {args.n} lines" + (f", no new battle after {deadline:%a %H:%M}" if deadline else ""))

    while True:
        done = count_lines(args.out)
        if done >= args.n:
            print(f"Reached {args.n} battles.")
            break
        if deadline and datetime.now() >= deadline:
            print(f"Past {deadline:%H:%M}; starting no new battles ({done}/{args.n} done).")
            break
        our_path = heldout[done % len(heldout)]
        print(f"Battle {done + 1}/{args.n}: our team {our_path.name}", flush=True)
        try:
            record = await play_one(player, args, our_path, teams)
        except Exception as e:
            #Nothing is logged for a battle that may not have started; wait and try again
            print(f"  failed before a result: {type(e).__name__}: {e}; retrying in {RETRY_WAIT_S} s", flush=True)
            record = None
        if record is None:
            await asyncio.sleep(RETRY_WAIT_S)
            continue
        append_line(args.out, record)
        print(f"  {record['result']} in {record['turns']} turns vs {record['opp_team']}; "
              f"ms/decision ours {record['our_ms_per_decision']}, PokéChamp {record['pokechamp_ms_per_decision']}",
              flush=True)


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags."""
    parser = argparse.ArgumentParser(description="Play PokeBot against PokéChamp on a local Showdown server.")
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="our model, e.g. models/bc/bc-best/best.pt (required)")
    parser.add_argument("--agent-name", required=True,
                        help="name for the results, e.g. bc; lines go to <out-dir>/<agent-name>.jsonl (required)")
    parser.add_argument("--pokechamp-user", required=True,
                        help="PokéChamp's Showdown username, as given to serve_pokechamp.py (required)")
    parser.add_argument("--username",
                        help="our Showdown username, as given to serve_pokechamp.py --opponent "
                             "(default: PokeBot-<random>)")
    parser.add_argument("--n", type=int, default=100,
                        help="target number of battles in the results file, counting earlier runs (default: 100)")
    parser.add_argument("--until", metavar="HH:MM",
                        help="start no new battle after this local time; the current one finishes (default: none)")
    parser.add_argument("--port", type=int, default=8002,
                        help="Showdown server port on localhost (default: 8002)")
    parser.add_argument("--sample", action="store_true",
                        help="sample our actions instead of always taking the most likely one (default: greedy)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="where our network runs; cpu leaves the GPU to Ollama (default: cpu)")
    parser.add_argument("--timeout-min", type=float, default=45,
                        help="forfeit and log as timeout a battle running longer than this (default: 45)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="folder for <agent-name>.jsonl (default: results/pokechamp)")
    parser.add_argument("--pokechamp-log", type=Path,
                        help="serve_pokechamp.py's --out file (default: <out-dir>/serve/<agent-name>.jsonl)")
    parser.add_argument("--model", default="llama3.1:8b",
                        help="model name to log if PokéChamp's line lacks one (default: llama3.1:8b)")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        parser.error(f"--checkpoint: {args.checkpoint} not found")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was given, but torch can't see a GPU")
    if args.n < 1:
        parser.error("--n must be at least 1")
    if args.until is not None:
        try:
            hour, minute = (int(part) for part in args.until.split(":"))
            assert 0 <= hour < 24 and 0 <= minute < 60
        except (ValueError, AssertionError):
            parser.error("--until must be a local time HH:MM, e.g. 21:30")
    if args.username is None:
        args.username = unique_account("PokeBot").username
    for flag in ("username", "pokechamp_user"):
        if len(getattr(args, flag)) > 18:
            parser.error(f"--{flag.replace('_', '-')}: Showdown allows at most 18 characters")

    checkpoint = args.checkpoint.resolve()
    args.checkpoint_label = (checkpoint.relative_to(PROJECT_ROOT).as_posix()
                             if checkpoint.is_relative_to(PROJECT_ROOT) else str(checkpoint))
    args.out = args.out_dir / f"{args.agent_name}.jsonl"
    args.pokechamp_log = args.pokechamp_log or args.out_dir / "serve" / f"{args.agent_name}.jsonl"
    args.gpu = gpu_name()
    return args


#Entry Point
def main():
    args = parse_args()
    with keep_awake():
        try:
            asyncio.run(run(args))
        except KeyboardInterrupt:
            print("Stopped; rerun the same command to resume.")


if __name__ == "__main__":
    main()
