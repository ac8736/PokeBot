"""
The evaluation matrix: every agent against poke-env's bots, an Elo round robin,
decision cost, and results/RESULTS.md.

Agents are BC (models/bc/bc-best/best.pt) and every run in --checkpoints-dir
whose config.json says "finished": true; a run named <recipe>-s<seed> belongs
to <recipe>. Three kinds of cells, each saved as one JSON file in --out:

    cells/  each agent vs random, maxpower and heuristic, on the held-out and the
            train teams, greedy and sampled; >= 400 battles (25 per team pair
            with 4 teams, 7 with 8; --quick: 1)
    elo/    bot vs bot, and head to head among BC and seed 0 of each recipe
            (sampled, held-out teams, >= 200 battles a pair); agent-vs-bot Elo
            games come from the held-out matrix cells of the same mode
    cost/   BC's ms per decision on each --cost-devices device (warm: each
            player's first decision is left out), played last and alone

Finished cells are skipped, so re-running carries on where it stopped. A cell
that fails or exceeds --cell-timeout writes nothing and is retried next run.
--parallel N shards the cells across Showdown servers on --base-port ..
--base-port+N-1, one worker process per server. This script never starts
servers; start them first with scripts/start_server.ps1 <port>.

--report-only plays nothing: it rebuilds --report (results/RESULTS.md), --out's
elo.json and cost.json from the saved cells, results/runs/ and the PokéChamp
JSONL files (that's how PokéChamp results that arrive later get merged in).
--cost-only plays only the cost cells of --cost-devices in an existing --out.

From the repo root, with servers on 8003 and 8004:
    .venv\\Scripts\\python.exe scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-14 --parallel 2 --base-port 8003
    .venv\\Scripts\\python.exe scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-14 --report-only
    .venv\\Scripts\\python.exe scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-14 --cost-only --cost-devices cpu cuda --base-port 8003
"""

import argparse
import asyncio
import csv
import itertools
import json
import math
import os
import platform
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BC_CHECKPOINT = PROJECT_ROOT / "models" / "bc" / "bc-best" / "best.pt"
BC_EVAL = PROJECT_ROOT / "models" / "bc" / "bc-best" / "eval_test.json"
DEFAULT_REPORT = PROJECT_ROOT / "results" / "RESULTS.md"
DEFAULT_POKECHAMP = PROJECT_ROOT / "results" / "pokechamp"
DEFAULT_RUNS = PROJECT_ROOT / "results" / "runs"

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.eval.elo import VIRTUAL_DRAWS, bootstrap, fit_bradley_terry  # noqa: E402
from pokebot.eval.pokechamp import load_pokechamp_results, read_lines, wilson  # noqa: E402
from pokebot.teams import load_team, team_set  # noqa: E402

#Constants
BOTS = ("random", "maxpower", "heuristic")
BOT_LABELS = {"random": "Random", "maxpower": "Max base power", "heuristic": "Heuristic"}
EVAL_TEAM_SETS = ("heldout", "train")
MODES = ("greedy", "sampled")
FORMAT = "gen9ou"
MATRIX_MIN_BATTLES = 400  #per agent / bot / team set / mode
ELO_MIN_BATTLES = 200     #per Elo pair
COST_MIN_BATTLES = 64     #per cost device
ELO_TEAM_SET, ELO_MODE = "heldout", "sampled"
COST_DEVICES = ("cpu", "cuda")
#Slide 12's rows, in order: recipe -> label
SLIDE_RECIPES = {"scratch-sparse": "PPO from scratch", "bc": "BC only",
                 "bcppo-sparse": "BC + PPO sparse", "bcppo-shaped": "BC + PPO shaped"}
RUN_NAME = re.compile(r"^(?P<recipe>.+)-s(?P<seed>\d+)$")
FORBIDDEN_PORTS = (8001, 8002)  #8001: tests' second server, 8002: PokéChamp
SESSION_PORT = 8000             #only with --quick (check_all.py's eval_quick)
POKECHAMP_PORT = 8002
WATCHDOG_GRACE_S = 300          #a worker that finishes no cell for --cell-timeout + this is killed
BOOTSTRAP_REPS, QUICK_BOOTSTRAP_REPS = 1000, 200
MISSING = "missing"             #how a value with no data shows in RESULTS.md


#Helpers
def portable(path: Path) -> str:
    """*path* relative to the repo (forward slashes) if inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def from_portable(path: str) -> Path:
    """Inverse of portable(): a repo-relative path resolved against the repo root."""
    return Path(path) if Path(path).is_absolute() else PROJECT_ROOT / path


def git_commit() -> str:
    """Short hash of HEAD, or "unknown" outside a git checkout."""
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def port_is_up(port: int) -> bool:
    """True if something accepts connections on localhost:*port*."""
    try:
        with socket.create_connection(("localhost", port), timeout=3):
            return True
    except OSError:
        return False


def write_json(path: Path, data: dict):
    """Write *data* as JSON atomically (temp file, then rename), so a killed run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    """The JSON in *path*, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def team_name(path: Path) -> str:
    """balance_gen9ou.txt -> balance (as bc_play.py names teams)."""
    return path.stem.removesuffix(f"_{FORMAT}")


def n_per_pair(min_battles: int, n_teams: int, quick: bool) -> int:
    """Battles per team pair so a cell has at least *min_battles* (1 with --quick)."""
    return 1 if quick else max(1, math.ceil(min_battles / n_teams ** 2))


#Agents
def training_info(run_dirs: list[Path]) -> dict | None:
    """
    Training wall-clock and hardware of one run, from the first of *run_dirs* holding config.json.

    Returns
    -------
    dict or None
        "hours" (the last "hours" in log.csv, which counts across resumes),
        "battles" (summed from log.csv), "device", "hardware", "budget_battles",
        "source" (the folder read); None if no folder has a config.json.
    """
    for run_dir in run_dirs:
        config = read_json(run_dir / "config.json")
        if config is None:
            continue
        hours, battles = None, 0
        log = run_dir / "log.csv"
        if log.exists():
            with log.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                hours = max(float(r["hours"]) for r in rows if r.get("hours"))
                battles = sum(int(float(r["battles"])) for r in rows if r.get("battles"))
        return {"hours": hours, "battles": battles, "device": config.get("device"),
                "hardware": config.get("hardware") or {}, "budget_battles": config.get("budget_battles"),
                "threads": config.get("threads"), "source": portable(run_dir)}
    return None


def param_count(checkpoint: Path) -> int:
    """Parameters of the network in *checkpoint* (loaded on the CPU)."""
    from pokebot.model import load_checkpoint
    net, _ = load_checkpoint(checkpoint, "cpu")
    return sum(p.numel() for p in net.parameters())


def discover_agents(checkpoints_dir: Path, runs_dir: Path) -> tuple[list[dict], list[dict]]:
    """
    BC plus every finished run in *checkpoints_dir*.

    Returns
    -------
    agents : list[dict]
        "name", "recipe", "seed" (None for BC), "checkpoint" (see portable()), "params", "training".
    skipped : list[dict]
        "name" and "reason" of every folder that isn't a finished <recipe>-s<seed> run.
    """
    agents = [{"name": "bc", "recipe": "bc", "seed": None, "checkpoint": portable(BC_CHECKPOINT),
               "params": param_count(BC_CHECKPOINT), "training": None}]
    skipped = []
    for run_dir in sorted(p for p in checkpoints_dir.iterdir() if p.is_dir()) if checkpoints_dir.exists() else []:
        name = run_dir.name
        match = RUN_NAME.match(name)
        config = read_json(run_dir / "config.json")
        if match is None:
            skipped.append({"name": name, "reason": "name is not <recipe>-s<seed>"})
        elif config is None:
            skipped.append({"name": name, "reason": "no readable config.json"})
        elif not config.get("finished"):
            skipped.append({"name": name, "reason": "not finished"})
        elif not (run_dir / "best.pt").exists():
            skipped.append({"name": name, "reason": "no best.pt"})
        else:
            agents.append({"name": name, "recipe": match["recipe"], "seed": int(match["seed"]),
                           "checkpoint": portable(run_dir / "best.pt"), "params": param_count(run_dir / "best.pt"),
                           "training": training_info([runs_dir / name, run_dir])})
    return agents, skipped


def elo_agents(agents: list[dict]) -> tuple[list[str], list[str]]:
    """BC plus seed 0 of each recipe (the lowest seed if a recipe has no seed 0), and notes on substitutions."""
    names, notes = ["bc"], []
    by_recipe: dict[str, list[dict]] = {}
    for a in agents:
        if a["recipe"] != "bc":
            by_recipe.setdefault(a["recipe"], []).append(a)
    for recipe, runs in sorted(by_recipe.items()):
        pick = min(runs, key=lambda a: a["seed"])
        if pick["seed"] != 0:
            notes.append(f"{recipe} has no finished seed 0; the Elo round robin uses {pick['name']}")
        names.append(pick["name"])
    return names, notes


#Planning
def plan_cells(manifest: dict) -> list[dict]:
    """Every matrix and Elo cell the manifest calls for (cost cells are planned separately)."""
    per_pair = manifest["n_per_pair"]
    cells = []
    for agent, bot, ts, mode in itertools.product([a["name"] for a in manifest["agents"]], BOTS, EVAL_TEAM_SETS,
                                                  MODES):
        cells.append({"id": f"cells/{agent}__{bot}__{ts}__{mode}", "kind": "matrix", "agent": agent,
                      "opponent": bot, "team_set": ts, "mode": mode, "n_per_pair": per_pair[ts]})
    pairs = list(itertools.combinations(BOTS, 2)) + list(itertools.combinations(manifest["elo_agents"], 2))
    for a, b in pairs:
        cells.append({"id": f"elo/{a}__{b}", "kind": "elo", "agent": a, "opponent": b, "team_set": ELO_TEAM_SET,
                      "mode": ELO_MODE, "n_per_pair": per_pair["elo"]})
    return cells


def plan_cost_cells(manifest: dict, devices: list[str]) -> list[dict]:
    """One cost cell per device: BC vs random, held-out teams, greedy, one battle at a time."""
    return [{"id": f"cost/{d}", "kind": "cost", "agent": "bc", "opponent": "random", "team_set": "heldout",
             "mode": "greedy", "device": d, "n_per_pair": manifest["n_per_pair"]["cost"]} for d in devices]


def cell_done(out: Path, cell: dict) -> bool:
    """True if *cell*'s JSON exists, matches it, and has at least the battles per pair it needs."""
    data = read_json(out / f"{cell['id']}.json")
    return (data is not None and data.get("agent") == cell["agent"] and data.get("opponent") == cell["opponent"]
            and data.get("n_per_pair", 0) >= cell["n_per_pair"])


def battles_of(cell: dict, manifest: dict) -> int:
    """Battles a cell will play."""
    return cell["n_per_pair"] * manifest["n_teams"][cell["team_set"]] ** 2


def shard(cells: list[dict], n: int, manifest: dict) -> list[list[dict]]:
    """Split *cells* into *n* shards of similar battle counts (largest first, each to the lightest shard)."""
    shards: list[list[dict]] = [[] for _ in range(n)]
    load = [0] * n
    for cell in sorted(cells, key=lambda c: -battles_of(c, manifest)):
        k = load.index(min(load))
        shards[k].append(cell)
        load[k] += battles_of(cell, manifest)
    return [s for s in shards if s]


#Worker
def teams_of(name: str) -> dict[str, str]:
    """Team name -> team text for one team set."""
    return {team_name(p): load_team(p) for p in team_set(name)}


async def play_cell(cell: dict, port: int, concurrency: int) -> dict:
    """Play one cell on localhost:*port* and return what its JSON file holds."""
    import torch

    from pokebot.eval.matchup import play_matchup, server_configuration
    from pokebot.model import load_checkpoint

    device = cell.get("device", "cpu")
    extra = {}
    if cell["kind"] == "cost":
        if device == "cuda" and not torch.cuda.is_available():
            return {**cell, "unavailable": True, "reason": "torch can't see a GPU"}
        extra = {"device_name": torch.cuda.get_device_name(0) if device == "cuda"
                 else (platform.processor() or platform.machine()),
                 "torch_threads": torch.get_num_threads(), "pokechamp_server_up": port_is_up(POKECHAMP_PORT)}
    agent = cell["agent_checkpoint"] if "agent_checkpoint" in cell else cell["agent"]
    if agent not in BOTS:
        agent, _ = load_checkpoint(from_portable(agent), device)
    opponent = cell["opponent"]
    if "opponent_checkpoint" in cell:
        opponent = from_portable(cell["opponent_checkpoint"])
    result = await play_matchup(agent, opponent, cell["mode"] == "greedy", teams_of(cell["team_set"]),
                                cell["n_per_pair"], device=device,
                                concurrency=1 if cell["kind"] == "cost" else concurrency,
                                server=server_configuration(port), detailed=True)
    return {**cell, **result, **extra}


async def run_worker(cells: list[dict], out: Path, port: int, concurrency: int, cells_at_once: int,
                     timeout_s: float) -> int:
    """Play *cells* on one server, *cells_at_once* at a time; returns how many failed."""
    slots = asyncio.Semaphore(cells_at_once)
    failed = 0
    done = 0

    async def one(cell: dict):
        nonlocal failed, done
        async with slots:
            start = time.perf_counter()
            try:
                result = await asyncio.wait_for(play_cell(cell, port, concurrency), timeout_s)
            except asyncio.TimeoutError:
                failed += 1
                print(f"FAILED {cell['id']}: timed out after {timeout_s / 60:g} min", flush=True)
                return
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAILED {cell['id']}: {type(e).__name__}: {e}", flush=True)
                return
            seconds = time.perf_counter() - start
            result.update(seconds=round(seconds, 1), port=port, git_commit=git_commit(),
                          timestamp=datetime.now().isoformat(timespec="seconds"))
            write_json(out / f"{cell['id']}.json", result)
            done += 1
            if result.get("unavailable"):
                summary = f"unavailable ({result['reason']})"
            else:
                lo, hi = result["ci95"]
                summary = (f"{result['wins']}/{result['battles']} = {result['win_rate']:.1%} "
                           f"[{lo:.0%}, {hi:.0%}]")
            print(f"DONE {cell['id']}: {summary} ({seconds:.0f}s, {done}/{len(cells)})", flush=True)

    await asyncio.gather(*(one(c) for c in cells))
    return failed


def worker_main(args: argparse.Namespace):
    """Entry point of one worker process (--worker-cells, --worker-port)."""
    import torch
    torch.set_num_threads(args.threads)
    cells = json.loads(Path(args.worker_cells).read_text(encoding="utf-8"))
    failed = asyncio.run(run_worker(cells, args.out, args.worker_port, args.concurrency, args.cells_at_once,
                                    args.cell_timeout * 60))
    #poke-env's background thread keeps websockets open; leave without waiting for it
    sys.stdout.flush()
    os._exit(1 if failed else 0)


#Running
def resolve_cells(cells: list[dict], manifest: dict) -> list[dict]:
    """Add the checkpoint paths workers need to load our agents."""
    paths = {a["name"]: a["checkpoint"] for a in manifest["agents"]}
    resolved = []
    for cell in cells:
        cell = dict(cell)
        if cell["agent"] in paths:
            cell["agent_checkpoint"] = paths[cell["agent"]]
        if cell["opponent"] in paths:
            cell["opponent_checkpoint"] = paths[cell["opponent"]]
        resolved.append(cell)
    return resolved


def run_shards(shards: list[list[dict]], args: argparse.Namespace, ports: list[int], cells_at_once: int) -> bool:
    """
    One worker process per shard, on its own port; returns True if every worker succeeded.

    Worker lines are printed with a [port] prefix (poke-env's warnings only go to
    <out>/logs/). A worker that finishes no cell for --cell-timeout plus
    WATCHDOG_GRACE_S is killed; its unfinished cells are retried next run.
    """
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    lines: queue.Queue = queue.Queue()
    workers = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, (cells, port) in enumerate(zip(shards, ports)):
            cells_file = Path(tmp) / f"shard-{k}.json"
            cells_file.write_text(json.dumps(cells), encoding="utf-8")
            command = [sys.executable, str(Path(__file__).resolve()), "--out", str(args.out),
                       "--worker-cells", str(cells_file), "--worker-port", str(port),
                       "--concurrency", str(args.concurrency), "--cells-at-once", str(cells_at_once),
                       "--threads", str(args.threads), "--cell-timeout", str(args.cell_timeout)]
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            log = (logs / f"worker-{port}.log").open("a", encoding="utf-8")
            log.write(f"--- {datetime.now().isoformat(timespec='seconds')}: {len(cells)} cells ---\n")

            def pump(proc: subprocess.Popen = proc, port: int = port, log: TextIO = log):
                """Copy one worker's output to the shared queue and its log file."""
                for line in proc.stdout:
                    lines.put((port, line.rstrip("\n")))
                    log.write(line)
                    log.flush()
                log.close()
            thread = threading.Thread(target=pump, daemon=True)
            thread.start()
            workers.append({"proc": proc, "port": port, "thread": thread, "last": time.monotonic(),
                            "cells": len(cells), "killed": False})
            print(f"[{port}] worker started: {len(cells)} cells", flush=True)

        limit = args.cell_timeout * 60 + WATCHDOG_GRACE_S
        by_port = {w["port"]: w for w in workers}
        while any(w["proc"].poll() is None for w in workers) or not lines.empty():
            try:
                port, line = lines.get(timeout=1)
            except queue.Empty:
                port, line = None, None
            if line is not None:
                if line.startswith(("DONE ", "FAILED ")):
                    by_port[port]["last"] = time.monotonic()
                if " - WARNING - " not in line and " - INFO - " not in line:
                    print(f"[{port}] {line}", flush=True)
            for w in workers:
                if w["proc"].poll() is None and time.monotonic() - w["last"] > limit:
                    print(f"[{w['port']}] no cell finished for {limit / 60:.0f} min; killing the worker "
                          f"(its unfinished cells are retried next run)", flush=True)
                    w["proc"].kill()
                    w["killed"] = True
        for w in workers:
            w["thread"].join(timeout=10)
        #Lines the readers queued after the loop's last look
        while not lines.empty():
            port, line = lines.get()
            if " - WARNING - " not in line and " - INFO - " not in line:
                print(f"[{port}] {line}", flush=True)
    ok = True
    for w in workers:
        code = w["proc"].returncode
        if code != 0 or w["killed"]:
            ok = False
            print(f"[{w['port']}] worker exited with code {code}{' (killed)' if w['killed'] else ''}", flush=True)
    return ok


def check_ports(ports: list[int], quick: bool) -> str | None:
    """Why *ports* can't be used, or None if they can."""
    for port in ports:
        if port in FORBIDDEN_PORTS:
            return f"port {port} is reserved (8001: tests, 8002: PokéChamp); use --base-port 8003 or higher"
        if port == SESSION_PORT and not quick:
            return "port 8000 is the session server; only --quick runs (check_all.py) may use it"
    down = [p for p in ports if not port_is_up(p)]
    if down:
        return (f"no Showdown server on port(s) {', '.join(map(str, down))}; start each with "
                f".\\scripts\\start_server.ps1 <port> (one at a time) and run again")
    return None


def build_manifest(args: argparse.Namespace) -> dict:
    """Agents, team counts and battles per pair for this run (written to <out>/manifest.json)."""
    agents, skipped = discover_agents(args.checkpoints_dir, args.runs_dir)
    elo, elo_notes = elo_agents(agents)
    n_teams = {ts: len(team_set(ts)) for ts in EVAL_TEAM_SETS}
    return {
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(), "quick": args.quick,
        "checkpoints_dir": portable(args.checkpoints_dir), "agents": agents, "skipped_runs": skipped,
        "elo_agents": elo, "elo_notes": elo_notes, "n_teams": n_teams,
        "teams": {ts: [team_name(p) for p in team_set(ts)] for ts in EVAL_TEAM_SETS},
        "n_per_pair": {ts: n_per_pair(MATRIX_MIN_BATTLES, n_teams[ts], args.quick) for ts in EVAL_TEAM_SETS}
                      | {"elo": n_per_pair(ELO_MIN_BATTLES, n_teams[ELO_TEAM_SET], args.quick),
                         "cost": n_per_pair(COST_MIN_BATTLES, n_teams["heldout"], args.quick)},
        "eval_hardware": {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
                          "platform": platform.platform()},
        "settings": {"concurrency": args.concurrency, "threads": args.threads, "cell_timeout_min": args.cell_timeout,
                     "parallel": args.parallel, "base_port": args.base_port},
    }


def play(args: argparse.Namespace) -> bool:
    """Play every pending cell (or only the cost cells with --cost-only); True if nothing failed."""
    manifest_path = args.out / "manifest.json"
    if args.cost_only:
        manifest = read_json(manifest_path)
        if manifest is None:
            sys.exit(f"--cost-only needs an existing evaluation in {args.out} (no manifest.json)")
        pending = []
    else:
        manifest = build_manifest(args)
        previous = read_json(manifest_path)
        if previous is not None and previous.get("quick") and not args.quick:
            print(f"{portable(manifest_path)} came from a --quick run; its cells are too short and get replayed.")
        write_json(manifest_path, manifest)
        print(f"Agents: {', '.join(a['name'] for a in manifest['agents'])}")
        for s in manifest["skipped_runs"]:
            print(f"Skipped {s['name']}: {s['reason']}")
        pending = [c for c in plan_cells(manifest) if not cell_done(args.out, c)]
    cost = [c for c in plan_cost_cells(manifest, args.cost_devices) if not cell_done(args.out, c)]
    print(f"{len(pending)} matrix/Elo cells and {len(cost)} cost cells to play "
          f"({sum(battles_of(c, manifest) for c in pending + cost):,} battles)", flush=True)

    ok = True
    cells_at_once = args.cells_at_once or (8 if args.quick else 2)
    if pending:
        shards = shard(resolve_cells(pending, manifest), args.parallel, manifest)
        ports = [args.base_port + k for k in range(len(shards))]
        problem = check_ports(ports, args.quick)
        if problem:
            sys.exit(problem)
        ok = run_shards(shards, args, ports, cells_at_once)
    #Cost last and alone: one worker, one cell at a time, nothing else playing
    if cost:
        problem = check_ports([args.base_port], args.quick)
        if problem:
            sys.exit(problem)
        ok = run_shards([resolve_cells(cost, manifest)], args, [args.base_port], 1) and ok
    return ok


#Statistics
def pooled(results: list[dict]) -> tuple[int, int]:
    """Total wins and battles over cell results."""
    return sum(r["wins"] for r in results), sum(r["battles"] for r in results)


def mean_std(values: list[float]) -> tuple[float, float | None]:
    """Mean and sample standard deviation (None for fewer than two values)."""
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def pct(x: float) -> str:
    """A rate as a percentage with one decimal, e.g. 81.2%."""
    return f"{100 * x:.1f}%"


def ci_text(lo: float, hi: float) -> str:
    """An interval in percentage points, e.g. [78.9, 83.3]."""
    return f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def run_text(wins: int, n: int) -> str:
    """One model's win rate with its Wilson CI and battle count."""
    if n == 0:
        return MISSING
    lo, hi = wilson(wins, n)
    return f"{pct(wins / n)} {ci_text(lo, hi)}, n={n}"


def group_text(per_run: list[tuple[str, int, int]]) -> str:
    """
    A recipe's win rate over its runs: mean ± std across seeds, pooled Wilson CI, seeds and battles.

    *per_run* holds (run name, wins, battles) of the runs that have data.
    """
    if not per_run:
        return MISSING
    wins, n = sum(r[1] for r in per_run), sum(r[2] for r in per_run)
    lo, hi = wilson(wins, n)
    if len(per_run) == 1:
        seed = RUN_NAME.match(per_run[0][0])
        return f"{run_text(wins, n)}" + (f" (s{seed['seed']} only)" if seed else "")
    mean, std = mean_std([r[1] / r[2] for r in per_run])
    return f"{pct(mean)} ± {100 * std:.1f} (pooled {ci_text(lo, hi)}; {len(per_run)} seeds, n={n})"


#Report data
def load_pokechamp(pokechamp_dir: Path) -> tuple[dict, dict]:
    """
    PokéChamp results: per-agent summaries (load_pokechamp_results) and counts per (agent, mode).

    Returns
    -------
    summaries : dict
        load_pokechamp_results' output ({} if the folder doesn't exist).
    by_mode : dict
        (agent, mode) -> {"wins", "ties", "losses"} (timeouts and errors left out, as in the loader).
    """
    if not pokechamp_dir.exists():
        return {}, {}
    summaries = load_pokechamp_results(pokechamp_dir)
    by_mode: dict[tuple[str, str], dict] = {}
    for path in sorted(pokechamp_dir.glob("*.jsonl")):
        for record in read_lines(path):
            key = (record["agent"], record.get("mode", "greedy"))
            counts = by_mode.setdefault(key, {"wins": 0, "ties": 0, "losses": 0})
            result = record["result"]
            if result in ("win", "tie", "loss"):
                counts[{"win": "wins", "tie": "ties", "loss": "losses"}[result]] += 1
    return summaries, by_mode


def pokechamp_machines_note(pokechamp_dir: Path, summaries: dict) -> list[str]:
    """
    A note for the cost section when PokéChamp's battles ran on more than one machine.

    Win rates from every machine count as long as PokéChamp's settings (model,
    algorithm, commit) match, so the note says whether they do; latency only
    compares on one machine, which the ratio column already handles.
    """
    gpus = {agent: s["gpu"] for agent, s in summaries.items() if s.get("gpu")}
    if len(set(gpus.values())) < 2:
        return []
    settings = {json.dumps(r.get("pokechamp_settings"), sort_keys=True) for path in sorted(pokechamp_dir.glob("*.jsonl"))
                for r in read_lines(path)}
    commits = sorted({json.loads(s).get("pokechamp_commit") or MISSING for s in settings if s != "null"})
    same = (f"every line has the same PokéChamp settings (model, algorithm, commit {', '.join(commits)}), so the win "
            f"rates from every machine count" if len(settings) == 1 else
            f"PokéChamp's settings differ between lines (commits {', '.join(commits)}); compare win rates with care")
    return ["", f"PokéChamp's battles ran on {len(set(gpus.values()))} machines (Machine GPU, the `gpu` field of each "
                f"JSONL line: {'; '.join(f'{a} on {g}' for a, g in gpus.items())}). {same[0].upper()}{same[1:]}. "
                f"Latency only compares on one machine: the ratio uses only battles on this laptop's GPU."]


def load_cells(out: Path, cells: list[dict]) -> tuple[dict, list[str]]:
    """Saved results of *cells* by id, and the ids that are missing."""
    found, missing = {}, []
    for cell in cells:
        if cell_done(out, cell):
            found[cell["id"]] = read_json(out / f"{cell['id']}.json")
        else:
            missing.append(cell["id"])
    return found, missing


def node(agent: str, mode: str) -> str:
    """Elo node of one of our agents in one mode (bots are one node each)."""
    return agent if agent in BOTS else f"{agent}[{mode}]"


def elo_pairs(manifest: dict, results: dict, pc_by_mode: dict) -> list[dict]:
    """
    Every pairwise count behind the Elo fit.

    Our agents are separate greedy and sampled nodes. Agent-vs-bot edges come
    from the held-out matrix cells of that mode, head-to-head edges are sampled,
    and PokéChamp's edges attach to the mode each JSONL line was played in.
    """
    pairs = []
    known = {a["name"] for a in manifest["agents"]}
    pc_agents = sorted({agent for agent, _ in pc_by_mode})
    in_elo = list(manifest["elo_agents"]) + [a for a in pc_agents if a in known and a not in manifest["elo_agents"]]
    for agent, bot, mode in itertools.product(in_elo, BOTS, MODES):
        r = results.get(f"cells/{agent}__{bot}__{ELO_TEAM_SET}__{mode}")
        if r:
            pairs.append({"a": node(agent, mode), "b": bot, "a_wins": r["wins"], "ties": r["ties"],
                          "b_wins": r["battles"] - r["wins"] - r["ties"], "source": f"matrix ({ELO_TEAM_SET}, {mode})"})
    for a, b in list(itertools.combinations(BOTS, 2)) + list(itertools.combinations(manifest["elo_agents"], 2)):
        r = results.get(f"elo/{a}__{b}")
        if r:
            pairs.append({"a": node(a, ELO_MODE), "b": node(b, ELO_MODE), "a_wins": r["wins"], "ties": r["ties"],
                          "b_wins": r["battles"] - r["wins"] - r["ties"], "source": f"round robin ({ELO_MODE})"})
    for (agent, mode), c in sorted(pc_by_mode.items()):
        if c["wins"] + c["ties"] + c["losses"]:
            pairs.append({"a": node(agent, mode), "b": "pokechamp", "a_wins": c["wins"], "ties": c["ties"],
                          "b_wins": c["losses"], "source": f"PokéChamp JSONL ({mode})"})
    return pairs


def compute_elo(pairs: list[dict], quick: bool) -> dict:
    """Bradley-Terry fit with bootstrap CIs, anchored at random = 1000."""
    tuples = [(p["a"], p["b"], p["a_wins"], p["ties"], p["b_wins"]) for p in pairs]
    if not any(t[0] == "random" or t[1] == "random" for t in tuples):
        return {"ratings": {}, "ci95": {}, "dropped": sorted({t[0] for t in tuples} | {t[1] for t in tuples}),
                "games": {}, "reps": 0}
    fit = fit_bradley_terry(tuples)
    reps = QUICK_BOOTSTRAP_REPS if quick else BOOTSTRAP_REPS
    return {**fit, "ci95": bootstrap(tuples, reps), "reps": reps}


def recipe_cells(manifest: dict, results: dict, recipe: str, bot: str, ts: str, mode: str) -> list[dict]:
    """Saved matrix cells of every run of *recipe* against *bot* (only the runs that have one)."""
    runs = [a["name"] for a in manifest["agents"] if a["recipe"] == recipe]
    return [results[k] for k in (f"cells/{run}__{bot}__{ts}__{mode}" for run in runs) if k in results]


def pooled_pairs(cells: list[dict]) -> dict[tuple[str, str], tuple[int, int]]:
    """(our team, opponent team) -> wins and battles, summed over the per-pair counts of *cells*."""
    pairs: dict[tuple[str, str], tuple[int, int]] = {}
    for cell in cells:
        for key, p in cell.get("pairs", {}).items():
            ours, theirs = key.split(" vs ")
            wins, battles = pairs.get((ours, theirs), (0, 0))
            pairs[(ours, theirs)] = (wins + p["wins"], battles + p["battles"])
    return pairs


def pairs_rate(pairs: dict[tuple[str, str], tuple[int, int]], side: int | None = None,
               team: str | None = None, keep: bool = True) -> float | None:
    """
    Win rate over the team pairs whose *side* (0: ours, 1: opponent's) is *team* (or isn't, if not *keep*).

    With *side* None every pair counts. Returns None if no battles are left.
    """
    picked = [wb for key, wb in pairs.items() if side is None or (key[side] == team) == keep]
    battles = sum(b for _, b in picked)
    return sum(w for w, _ in picked) / battles if battles else None


def leave_one_out(pairs: dict[tuple[str, str], tuple[int, int]], teams: list[str]) -> dict[str, float | None]:
    """Win rate with one team left out, once as our team and once as the opponent's: "our <team>" / "their <team>"."""
    return {f"{label} {team}": pairs_rate(pairs, side, team, keep=False)
            for side, label in ((0, "our"), (1, "their")) for team in teams}


def laptop_gpu(manifest: dict, cost: dict) -> str | None:
    """This laptop's GPU name: from the CUDA cost cell, else from the runs' training hardware."""
    cuda = cost.get("cuda")
    if cuda and cuda.get("device_name"):
        return cuda["device_name"]
    for a in manifest["agents"]:
        gpu = ((a.get("training") or {}).get("hardware") or {}).get("gpu")
        if gpu:
            return gpu
    return None


#Report
def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def recipes_in_order(manifest: dict) -> list[str]:
    """Slide 12's recipes that have agents, in slide order, then any other recipe by name."""
    present = {a["recipe"] for a in manifest["agents"]}
    return [r for r in SLIDE_RECIPES if r in present] + sorted(present - set(SLIDE_RECIPES))


def summary_table(manifest: dict, results: dict, pc_by_mode: dict, ts: str, mode: str) -> list[str]:
    """Slide-12-shaped table: one row per recipe, one column per bot plus PokéChamp."""
    rows = []
    for recipe in recipes_in_order(manifest):
        runs = [a["name"] for a in manifest["agents"] if a["recipe"] == recipe]
        row = [SLIDE_RECIPES.get(recipe, recipe)]
        for bot in BOTS:
            per_run = []
            for run in runs:
                r = results.get(f"cells/{run}__{bot}__{ts}__{mode}")
                if r:
                    per_run.append((run, r["wins"], r["battles"]))
            row.append(group_text(per_run))
        if ts != "heldout":
            row.append("n/a (held-out teams only)")
        else:
            per_run = []
            for run in runs:
                c = pc_by_mode.get((run, mode))
                if c and c["wins"] + c["ties"] + c["losses"]:
                    per_run.append((run, c["wins"], c["wins"] + c["ties"] + c["losses"]))
            row.append(group_text(per_run) if per_run else "not run")
        rows.append(row)
    return table(["Agent", *(BOT_LABELS[b] for b in BOTS), "PokéChamp"], rows)


def detail_table(manifest: dict, results: dict, ts: str, mode: str) -> list[str]:
    """Every agent's win rate against each bot: wins/battles, rate and Wilson CI."""
    rows = []
    for a in manifest["agents"]:
        row = [a["name"]]
        for bot in BOTS:
            r = results.get(f"cells/{a['name']}__{bot}__{ts}__{mode}")
            row.append(f"{r['wins']}/{r['battles']} = {pct(r['wins'] / r['battles'])} "
                       f"{ci_text(*wilson(r['wins'], r['battles']))}" if r and r["battles"] else MISSING)
        rows.append(row)
    return table(["Run", *(BOT_LABELS[b] for b in BOTS)], rows)


def points(x: float) -> str:
    """A difference of rates in percentage points with its sign, e.g. +14.0."""
    return f"{100 * x:+.1f}"


def gap_table(manifest: dict, results: dict) -> list[str]:
    """Train vs held-out win rate of every recipe against each bot and mode, the gap and whether the CIs overlap."""
    rows = []
    for recipe, bot, mode in itertools.product(recipes_in_order(manifest), BOTS, MODES):
        row = [SLIDE_RECIPES.get(recipe, recipe), BOT_LABELS[bot], mode]
        counts = {ts: pooled(recipe_cells(manifest, results, recipe, bot, ts, mode)) for ts in ("train", "heldout")}
        row += [run_text(*counts["train"]), run_text(*counts["heldout"])]
        if all(n for _, n in counts.values()):
            (tw, tn), (hw, hn) = counts["train"], counts["heldout"]
            (tlo, thi), (hlo, hhi) = wilson(tw, tn), wilson(hw, hn)
            row += [points(tw / tn - hw / hn), "yes" if tlo <= hhi and hlo <= thi else "no"]
        else:
            row += [MISSING, MISSING]
        rows.append(row)
    return table(["Agent", "Opponent", "Mode", "Train teams", "Held-out teams", "Gap (points)", "CIs overlap"], rows)


def team_table(manifest: dict, results: dict, side: int) -> list[str]:
    """Held-out win rate of every recipe by our team (*side* 0) or by the opponent's team (*side* 1)."""
    teams = manifest["teams"]["heldout"]
    rows = []
    for recipe, bot, mode in itertools.product(recipes_in_order(manifest), BOTS, MODES):
        pairs = pooled_pairs(recipe_cells(manifest, results, recipe, bot, "heldout", mode))
        rates = [pairs_rate(pairs, side, team) for team in teams]
        rows.append([SLIDE_RECIPES.get(recipe, recipe), BOT_LABELS[bot], mode,
                     *(pct(r) if r is not None else MISSING for r in rates)])
    return table(["Agent", "Opponent", "Mode", *teams], rows)


def leave_one_out_table(manifest: dict, results: dict) -> list[str]:
    """
    Every comparison between two recipes, and whether leaving out any one held-out team changes its direction.

    A team is left out once as our team and once as the opponent's team (each
    time from both recipes' battles), seeds pooled. The direction counts as
    changed if the difference has the other sign or is zero.
    """
    teams = manifest["teams"]["heldout"]
    order = recipes_in_order(manifest)
    rows = []
    for (b, a), bot, mode in itertools.product(itertools.combinations(order, 2), BOTS, MODES):
        label = f"{SLIDE_RECIPES.get(a, a)} vs {SLIDE_RECIPES.get(b, b)}"
        pairs = {r: pooled_pairs(recipe_cells(manifest, results, r, bot, "heldout", mode)) for r in (a, b)}
        full = {r: pairs_rate(pairs[r]) for r in (a, b)}
        loo = {r: leave_one_out(pairs[r], teams) for r in (a, b)}
        if None in full.values() or any(None in v.values() for v in loo.values()):
            rows.append([label, BOT_LABELS[bot], mode, MISSING, MISSING, MISSING, MISSING, MISSING])
            continue
        diff = full[a] - full[b]
        diffs = {k: loo[a][k] - loo[b][k] for k in loo[a]}
        changed = [k for k, d in diffs.items() if d * diff <= 0]
        if diff == 0:
            verdict = "no direction (tied)"
        else:
            verdict = "kept" if not changed else "changes when leaving out " + ", ".join(changed)
        rows.append([label, BOT_LABELS[bot], mode, points(diff),
                     f"{pct(min(loo[a].values()))} - {pct(max(loo[a].values()))}",
                     f"{pct(min(loo[b].values()))} - {pct(max(loo[b].values()))}",
                     f"{points(min(diffs.values()))} to {points(max(diffs.values()))}", verdict])
    return table(["A vs B", "Opponent", "Mode", "A - B (points)", "A, one team left out", "B, one team left out",
                  "A - B, one team left out", "Direction"], rows)


def generalization_section(manifest: dict, results: dict) -> list[str]:
    """Section 7: train vs held-out gap, held-out win rate per team, leave-one-team-out robustness."""
    seeds = max([sum(a["recipe"] == r for a in manifest["agents"]) for r in recipes_in_order(manifest)] or [1])
    per_team = manifest["n_per_pair"]["heldout"] * manifest["n_teams"]["heldout"]
    return ["## 7. Generalization", "",
            "From the saved matrix cells only (no battles of its own). Recipes pool all their seeds' battles; "
            "intervals are 95% Wilson on the pooled battles. The intervals treat every battle as independent, so "
            "they capture battle-to-battle noise but not team-level variance.", "",
            "### 7a. Train vs held-out teams", "",
            "Gap = train win rate minus held-out win rate, in percentage points.", "",
            *gap_table(manifest, results), "",
            "### 7b. Held-out teams, by our team", "",
            f"Win rate with each held-out team as ours, against all {manifest['n_teams']['heldout']} held-out "
            f"teams ({per_team} battles per run and team, up to {per_team * seeds} for a recipe).", "",
            *team_table(manifest, results, 0), "",
            "### 7c. Held-out teams, by opponent team", "",
            f"Win rate against each held-out team, with all {manifest['n_teams']['heldout']} held-out teams as "
            f"ours (same battle counts as 7b).", "",
            *team_table(manifest, results, 1), "",
            "### 7d. Leave one team out", "",
            "Every comparison between two recipes on held-out teams, redone with one team left out of both "
            "recipes' battles: once as our team (\"our <team>\") and once as the opponent's (\"their <team>\"), "
            f"{2 * manifest['n_teams']['heldout']} leave-outs in all. The A and B columns give the lowest and "
            "highest of each recipe's leave-one-out win rates; \"Direction\" says whether A - B keeps its sign "
            "in every leave-out (a difference of zero counts as a change).", "",
            *leave_one_out_table(manifest, results), ""]


def build_report(args: argparse.Namespace, manifest: dict) -> tuple[str, dict, dict, list[str]]:
    """RESULTS.md text, elo.json and cost.json contents, and the missing cell ids."""
    cells = plan_cells(manifest)
    results, missing = load_cells(args.out, cells)
    cost = {}
    for d in COST_DEVICES:
        data = read_json(args.out / "cost" / f"{d}.json")
        if data is not None:
            cost[d] = data
    pc_summaries, pc_by_mode = load_pokechamp(args.pokechamp_dir)
    #Fresh training info where results/runs/ has it, else what the manifest saved
    for a in manifest["agents"]:
        if a["seed"] is not None:
            a["training"] = training_info([args.runs_dir / a["name"]]) or a.get("training")

    pairs = elo_pairs(manifest, results, pc_by_mode)
    elo = compute_elo(pairs, manifest["quick"])
    gpu = laptop_gpu(manifest, cost)
    lines = ["# PokeBot results", ""]
    if manifest["quick"]:
        lines += ["> **QUICK RUN** (`--quick`: 1 battle per team pair). Smoke-test numbers, not for the report.", ""]
    lines += [f"Generated {datetime.now().isoformat(timespec='seconds')} by `scripts/eval_matrix.py` from "
              f"`{portable(args.out)}` (evaluation started {manifest['created']} at commit "
              f"`{manifest['git_commit']}`; report at commit `{git_commit()}`).", "",
              f"Teams: held-out = {', '.join(manifest['teams']['heldout'])}; train = "
              f"{', '.join(manifest['teams']['train'])}. Battles per team pair: held-out "
              f"{manifest['n_per_pair']['heldout']}, train {manifest['n_per_pair']['train']}, "
              f"Elo {manifest['n_per_pair']['elo']}, cost {manifest['n_per_pair']['cost']}.", "",
              "Win rates count ties as not won. Each cell: win rate, 95% Wilson interval in brackets, and n = "
              "battles. Recipe rows with several seeds show mean ± sample std across seeds, the Wilson interval "
              "of all their battles pooled, the number of seeds and the total battles.", ""]

    #1 and 2: summary tables
    sections = [("heldout", "greedy", "## 1. Held-out teams, greedy (slide 12)"),
                ("heldout", "sampled", "## 2a. Held-out teams, sampled"),
                ("train", "greedy", "## 2b. Train teams, greedy"),
                ("train", "sampled", "## 2c. Train teams, sampled")]
    for ts, mode, title in sections:
        lines += [title, "", *summary_table(manifest, results, pc_by_mode, ts, mode), ""]
    lines += ["### Per run", ""]
    for ts, mode, _ in sections:
        lines += [f"**{ts}, {mode}**", "", *detail_table(manifest, results, ts, mode), ""]

    #3: Elo
    lines += ["## 3. Elo", "",
              f"Maximum-likelihood Bradley-Terry fit of every pairwise count below, anchored at Random = 1000; "
              f"95% intervals from {elo['reps']} bootstrap resamples of the battles within each pair. Ties count "
              f"as half a win to each side, and each pair also gets {VIRTUAL_DRAWS:g} virtual draw so an agent that "
              f"never won or never lost still gets a finite rating. Our agents are separate greedy and sampled "
              f"nodes: they are different policies (argmax vs sampling from the same network), so pooling their "
              f"games would blend two strengths. Bots are one node each. Agent-vs-bot games come from the "
              f"held-out matrix cells of the same mode, head-to-head games are sampled, and PokéChamp's games "
              f"attach to the mode they were played in.", ""]
    if elo["ratings"]:
        ranked = sorted(elo["ratings"], key=lambda a: -elo["ratings"][a])
        lines += table(["Agent", "Elo", "95% CI", "Battles"],
                       [[a, f"{elo['ratings'][a]:.0f}", f"[{elo['ci95'][a][0]:.0f}, {elo['ci95'][a][1]:.0f}]",
                         elo["games"][a]] for a in ranked])
    else:
        lines.append(f"Elo: {MISSING} (no games involving random yet)")
    if elo["dropped"]:
        lines += ["", f"Not connected to Random by any battles, so left out: {', '.join(elo['dropped'])}."]
    lines += ["", "**Pairwise counts**", "",
              *table(["A", "B", "A wins", "Ties", "B wins", "Battles", "Source"],
                     [[p["a"], p["b"], p["a_wins"], p["ties"], p["b_wins"], p["a_wins"] + p["ties"] + p["b_wins"],
                       p["source"]] for p in pairs]), ""]

    #4: cost
    provisional = any(c.get("pokechamp_server_up") for c in cost.values())
    lines += ["## 4. Cost", ""]
    if provisional:
        lines += ["> **Provisional:** measured while PokéChamp's server (port 8002) was up on this laptop, so CPU "
                  "and GPU were shared. Re-measure on an idle machine (README \"Evaluation\", clean cost numbers).", ""]
    lines += ["**PokéChamp vs ours, from the PokéChamp JSONL** (mean ms per decision per battle, timeouts and "
              f"errors included; the ratio only where the battles ran on this laptop's GPU, {gpu or MISSING})", ""]
    pc_rows = []
    for agent, s in pc_summaries.items():
        same = gpu is not None and s.get("gpu") == gpu
        ratio = (f"{s['pokechamp_ms'] / s['our_ms']:,.0f}x" if same and s["our_ms"] and s["pokechamp_ms"]
                 else "different machine, ratio not comparable" if not same else MISSING)
        pc_rows.append([agent, f"{s['our_ms']:.2f}" if s["our_ms"] is not None else MISSING,
                        f"{s['pokechamp_ms']:,.0f}" if s["pokechamp_ms"] is not None else MISSING, ratio,
                        s.get("model") or MISSING, s.get("gpu") or MISSING,
                        s["battles"] + s["timeouts"] + s["errors"]])
    lines += (table(["Agent", "Ours (ms)", "PokéChamp (ms)", "PokéChamp / ours", "PokéChamp model", "Machine GPU",
                     "Battles"], pc_rows) if pc_rows else ["No PokéChamp games yet."])
    lines += pokechamp_machines_note(args.pokechamp_dir, pc_summaries)
    lines += ["", "**Our ms per decision** (BC vs Random, held-out teams, greedy, one battle at a time; warm: the "
              "first decision, which pays for warm-up, left out; includes encoding the battle and the legal-action "
              "mask)",
              ""]
    cost_rows = []
    for d in COST_DEVICES:
        c = cost.get(d)
        if c is None:
            cost_rows.append([d.upper(), f"not measured yet (run --cost-only --cost-devices {d})", "", "", ""])
        elif c.get("unavailable"):
            cost_rows.append([d.upper(), f"unavailable: {c['reason']}", "", "", ""])
        else:
            cost_rows.append([d.upper(), f"{c['ms_per_decision_warm']:.2f}", c["decisions"], c["battles"],
                              f"{c['device_name']}" + (f", {c['torch_threads']} torch threads" if d == "cpu" else "")])
    lines += table(["Device", "ms / decision", "Decisions", "Battles", "Hardware"], cost_rows)
    params = sorted({a["params"] for a in manifest["agents"]})
    lines += ["", f"**Parameters:** {', '.join(f'{p:,}' for p in params)}"
              + (" (every agent has the same network)" if len(params) == 1 else ""), "",
              "**Training wall-clock** (from each run's log.csv and config.json)", ""]
    train_rows = []
    for a in manifest["agents"]:
        if a["seed"] is None:
            continue
        t = a.get("training")
        if not t:
            train_rows.append([a["name"], MISSING, "", "", "", "", "", ""])
            continue
        hw = t["hardware"]
        train_rows.append([a["name"], f"{t['hours']:.2f}" if t["hours"] is not None else MISSING,
                           t["device"] or MISSING, hw.get("cpu", MISSING), hw.get("cpu_count", MISSING),
                           hw.get("gpu") or "none", f"{t['battles']:,}", t["source"]])
    lines += table(["Run", "Hours", "Device", "CPU", "Logical cores", "GPU", "Battles", "Read from"],
                   train_rows) if train_rows else ["No PPO runs."]

    #5: BC sanity
    lines += ["", "## 5. BC sanity check", ""]
    bc_eval = read_json(BC_EVAL)
    if bc_eval:
        baselines = ("random", "common", "max_bp")
        model = [k for k in bc_eval["results"] if k not in baselines]
        rows = [[k + (" (BC model)" if k in model else " (baseline)"), pct(v["top1/all"]), pct(v["top3/all"])]
                for k, v in bc_eval["results"].items()]
        lines += [f"Held-out human decisions (`{portable(BC_EVAL)}`, split `{bc_eval['split']}`, "
                  f"{bc_eval['examples']:,} decisions):", "", *table(["Predictor", "Top-1", "Top-3"], rows)]
    else:
        lines.append(f"{MISSING}: {portable(BC_EVAL)} not found")

    #6: battles and gaps
    matrix_battles = sum(r["battles"] for k, r in results.items() if k.startswith("cells/"))
    elo_battles = sum(r["battles"] for k, r in results.items() if k.startswith("elo/"))
    cost_battles = sum(c.get("battles", 0) for c in cost.values())
    pc_battles = sum(s["battles"] for s in pc_summaries.values())
    present = {a["recipe"] for a in manifest["agents"]}
    pc_missing = [a["name"] for a in manifest["agents"] if not any(k[0] == a["name"] for k in pc_by_mode)]
    lines += ["", "## 6. Battles and gaps", "",
              *table(["Source", "Battles"], [["Matrix cells", f"{matrix_battles:,}"],
                                             ["Elo round robin (bot vs bot, head to head)", f"{elo_battles:,}"],
                                             ["Cost", f"{cost_battles:,}"],
                                             ["PokéChamp (wins + losses + ties)", f"{pc_battles:,}"]]), ""]
    gaps = []
    if missing:
        gaps.append(f"Missing or failed cells ({len(missing)}; re-run eval_matrix to retry): {', '.join(missing)}")
    for s in manifest["skipped_runs"]:
        gaps.append(f"Run {s['name']} not evaluated: {s['reason']}")
    absent = [SLIDE_RECIPES[r] for r in SLIDE_RECIPES if r not in present]
    if absent:
        gaps.append(f"Slide 12 rows with no finished runs: {', '.join(absent)}")
    gaps += manifest.get("elo_notes", [])
    if elo["dropped"]:
        gaps.append(f"Elo nodes not connected to Random: {', '.join(elo['dropped'])}")
    unknown_pc = sorted({k[0] for k in pc_by_mode} - {a["name"] for a in manifest["agents"]})
    if unknown_pc:
        gaps.append(f"PokéChamp agents not in this evaluation (in Elo through PokéChamp only): {', '.join(unknown_pc)}")
    if pc_missing:
        gaps.append(f"No PokéChamp games: {', '.join(pc_missing)}")
    for d in COST_DEVICES:
        if d not in cost:
            gaps.append(f"Cost on {d.upper()}: not measured yet")
    lines += [f"- {g}" for g in gaps] if gaps else ["Nothing missing."]
    lines.append("")

    #7: generalization
    lines += generalization_section(manifest, results)

    elo_json = {"method": "Bradley-Terry maximum likelihood (MM), ties = half a win each, "
                          f"{VIRTUAL_DRAWS:g} virtual draw per pair, anchor random = 1000, percentile bootstrap",
                "ratings": elo["ratings"], "ci95": elo["ci95"], "games": elo["games"], "dropped": elo["dropped"],
                "bootstrap_reps": elo["reps"], "pairs": pairs}
    cost_json = {"provisional": provisional, "laptop_gpu": gpu, "devices": cost, "params": params,
                 "pokechamp": pc_summaries,
                 "training": {a["name"]: a.get("training") for a in manifest["agents"] if a["seed"] is not None}}
    return "\n".join(lines), elo_json, cost_json, missing


def report(args: argparse.Namespace) -> list[str]:
    """Rebuild --report, <out>/elo.json and <out>/cost.json; returns the missing cell ids."""
    manifest = read_json(args.out / "manifest.json")
    if manifest is None:
        sys.exit(f"no evaluation in {args.out} (no manifest.json); run eval_matrix.py without --report-only first")
    text, elo_json, cost_json, missing = build_report(args, manifest)
    write_json(args.out / "elo.json", elo_json)
    write_json(args.out / "cost.json", cost_json)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    print(f"Wrote {portable(args.report)}, {portable(args.out / 'elo.json')} and {portable(args.out / 'cost.json')}"
          + (f"; {len(missing)} cells missing" if missing else ""))
    return missing


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags."""
    parser = argparse.ArgumentParser(description="Evaluation matrix, Elo round robin, cost and RESULTS.md.")
    parser.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints" / "ppo",
                        help="folder of <recipe>-s<seed> runs; only those whose config.json says \"finished\": true "
                             "are evaluated (default: checkpoints/ppo)")
    parser.add_argument("--out", type=Path, required=True,
                        help="folder for the cell JSON files, elo.json and cost.json, e.g. results/2026-12-14 "
                             "(required)")
    parser.add_argument("--parallel", type=int, default=1,
                        help="servers to shard the cells across, on --base-port .. --base-port+N-1 (default: 1)")
    parser.add_argument("--base-port", type=int, default=8003,
                        help="port of the first server; 8001 and 8002 are never used, 8000 only with --quick "
                             "(default: 8003)")
    parser.add_argument("--quick", action="store_true",
                        help="1 battle per team pair everywhere, for smoke tests (default: off)")
    parser.add_argument("--report-only", action="store_true",
                        help="play nothing; rebuild the report, elo.json and cost.json from the saved results "
                             "(default: off)")
    parser.add_argument("--cost-only", action="store_true",
                        help="play only the cost cells of --cost-devices in an existing --out, then rebuild the "
                             "report (default: off)")
    parser.add_argument("--cost-devices", nargs="+", choices=COST_DEVICES, default=["cpu"],
                        help="devices to measure ms per decision on (default: cpu)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="where the Markdown report goes (default: results/RESULTS.md)")
    parser.add_argument("--pokechamp-dir", type=Path, default=DEFAULT_POKECHAMP,
                        help="folder of PokéChamp JSONL files (default: results/pokechamp)")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS,
                        help="folder of committed run configs and logs (default: results/runs)")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="battles a cell plays at once (default: 8; cost cells always play 1)")
    parser.add_argument("--cells-at-once", type=int,
                        help="cells each server plays at once (default: 2, or 8 with --quick)")
    parser.add_argument("--threads", type=int, default=2,
                        help="torch CPU threads per worker process (default: 2)")
    parser.add_argument("--cell-timeout", type=float, default=60,
                        help="minutes before a cell is given up and left for the next run (default: 60)")
    parser.add_argument("--worker-cells", help=argparse.SUPPRESS)
    parser.add_argument("--worker-port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.parallel < 1:
        parser.error("--parallel must be at least 1")
    if args.report_only and args.cost_only:
        parser.error("give either --report-only or --cost-only, not both")
    return args


#Entry Point
def main():
    args = parse_args()
    if args.worker_cells:
        worker_main(args)
        return
    ok = True
    if not args.report_only:
        start = time.perf_counter()
        ok = play(args)
        print(f"Playing took {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    else:
        print("Report only: played 0 battles")
    missing = report(args)
    if not ok or missing:
        print("Some cells failed or are missing; run the same command again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
