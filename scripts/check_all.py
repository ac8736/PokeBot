"""
The project's single regression runner: runs every check and prints a
PASS / FAIL / SKIP table.

Checks come in three groups:

    offline   needs neither the server nor the data (environment, BC checkpoint, .gitignore, teams,
              Showdown logs separate per port, PPO math, PokéChamp results loader, eval report rebuild,
              ppo_seeds config check, overnight plan, report figures)
    server    needs a Showdown server on localhost:8000 (smoke, actions, parity, BC strength, PPO runs,
              quick evaluation matrix)
    data      needs the PokéChamp battles in data/raw/gen9ou (skipped when they aren't there)

The results also go to results/checks/last.json, with the last lines of every
check's output. Send that file along when something fails.

Run from the repo root (start the server first for the server group):
    .venv\\Scripts\\python.exe scripts/check_all.py
    .venv\\Scripts\\python.exe scripts/check_all.py --quick
    .venv\\Scripts\\python.exe scripts/check_all.py --cpu-only      (while PokéChamp uses the GPU)
    .venv\\Scripts\\python.exe scripts/check_all.py --offline
    .venv\\Scripts\\python.exe scripts/check_all.py --only bc_loads gitignore
    .venv\\Scripts\\python.exe scripts/check_all.py --list

Adding a check takes one Check(...) entry in CHECKS: a name, a group, either a
command (a script plus its arguments, run with this Python) or a function, and
what counts as passing (exit code 0, plus optional required output text or a
custom verify function).
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "gen9ou"
RESULTS_FILE = PROJECT_ROOT / "results" / "checks" / "last.json"
BC_CHECKPOINT = PROJECT_ROOT / "models" / "bc" / "bc-best" / "best.pt"
SHOWDOWN_DIR = PROJECT_ROOT / "pokemon-showdown"
POKECHAMP_FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "pokechamp"
EVAL_FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "eval_matrix" / "quick"  #an eval_quick output
PPO_CONFIG = PROJECT_ROOT / "models" / "ppo" / "bcppo-sparse-s0" / "config.json"  #real training hardware

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

#Constants
GROUPS = ("offline", "server", "data")
SERVER_HOST, SERVER_PORT = "localhost", 8000
TAIL_LINES = 40  #lines of output shown for a failed check (and kept in last.json)

BC_ENCODER_VERSION = 3
BC_PARAMS = 2_831_508
BC_MIN_WINS = 12  #of 16 greedy battles against the heuristic bot (BC wins ~95%)
HELDOUT_MIN_WINS = 12  #of 16 greedy battles against the random bot on the held-out teams

#eval_quick: BC plus two fake runs, so 3 agents x 3 bots x 2 team sets x 2 modes matrix cells, the 3 bot-vs-bot
#Elo pairs plus BC vs fake-s0 (seed 0 of the fake recipe), and the CPU cost cell
EVAL_FAKE_RUNS = ("fake-s0", "fake-s1")
EVAL_MATRIX_CELLS = 36
EVAL_ELO_CELLS = ("random__maxpower", "random__heuristic", "maxpower__heuristic", "bc__fake-s0")
EVAL_SECTIONS = ("## 1.", "## 2a.", "## 2b.", "## 2c.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.")
EVAL_QUICK_TIMEOUT_S = 2400

#overnight_dry: an empty checkpoints folder (all 9 runs left), 5 battles/s per run, 2 servers, from 22:00
OVERNIGHT_RATE = 5.0
OVERNIGHT_RUNS = [f"{r}-s{s}" for s in (0, 1, 2) for r in ("bcppo-sparse", "scratch-sparse", "bcppo-shaped")]
OVERNIGHT_EVAL_CELLS, OVERNIGHT_EVAL_BATTLES = 130, 52_816  #BC + 9 runs, as README "Evaluation" counts them
PPO_SEEDS_RUN = "bcppo-sparse-s0"

#figures: what scripts/make_figures.py draws (keep in sync with its FIGURES)
FIGURE_NAMES = ("training_heuristic", "heldout_greedy", "heldout_sampled", "elo", "kl_to_bc", "sparse_vs_shaped",
                "cost", "generalization")

#Per-port Showdown logs (scripts/start_server.ps1 and .sh): the env var they set, and the marker of
#the line they add to config/config.js
LOGS_DIR_VAR = "POKEBOT_SHOWDOWN_LOGSDIR"
DEFAULT_SERVER_PORT = 8000  #the session server, which keeps the shared logs/ folder
ISOLATED_PORTS = (8003, 8004)  #two servers started side by side, as for training or overnight.py
LOGS_DIR_MARKER = "//PokeBot: per-port logs (scripts/start_server)"
#Showdown's own config loader and Monitor.logPath, run in node: where this process would write its logs
SHOWDOWN_PATHS_JS = (
    "global.Config = require('./dist/server/config-loader').load();"
    "const {Monitor} = require('./dist/server/monitor');"
    "console.log(JSON.stringify({logsdir: Config.logsdir || null, lastbattle: Monitor.logPath('lastbattle.txt').path,"
    "battles: Monitor.logPath('2026-12/gen9ou/').path, repl: Config.replsocketprefix}));"
    "process.exit(0);"
)

#Paths .gitignore must leave visible (committed outputs for the report), and paths it must keep hiding
NOT_IGNORED = [
    "results/RESULTS.md",
    "results/runs/bcppo-sparse-s0/log.csv",
    "results/2026-12-13/cells/bc__heuristic__heldout__greedy.json",
    "results/2026-12-13/elo.json",
    "results/pokechamp/bc.jsonl",
    "results/pokechamp/serve/bc.jsonl",
    "results/figures/heldout_greedy.png",
    "models/ppo/bcppo-sparse-s0/best.pt",
]
STILL_IGNORED = [
    "data/raw/gen9ou/x.parquet",
    "checkpoints/ppo/x/best.pt",
    "pokemon-showdown/x.log",
    "results/checks/last.json",
    "results/pokechamp/logs/x-serve.log",
    #Generated logs stay on disk only
    "results/overnight/x.log",
    "results/2026-12-13/logs/x.log",
    "results/pokechamp/serve/x.log",
]


#Registry
@dataclass
class Context:
    """What a check may depend on: the --quick flag and a scratch folder for its files."""
    quick: bool
    tmp: Path


@dataclass
class Check:
    """
    One regression check.

    Give either *command* (script path relative to the repo root plus arguments,
    or a function of the Context returning that list; run with sys.executable)
    or *function* (called with the Context; returns its output text and raises
    to fail). A command passes when it exits 0, its output contains *expect*
    (if given), and *verify* (if given) returns True.
    """
    name: str
    group: str  #"offline", "server" or "data"
    about: str  #one line for --list
    command: list[str] | Callable[[Context], list[str]] | None = None
    function: Callable[[Context], str] | None = None
    expect: str | None = None
    verify: Callable[[str, Context], tuple[bool, str]] | None = None  #(passed, note)
    timeout_s: int = 1800


#Check Functions
def check_bc_loads(ctx: Context) -> str:
    """The committed BC model loads under the current encoder and has the expected size."""
    from pokebot.model import load_checkpoint

    net, state = load_checkpoint(BC_CHECKPOINT)
    params = sum(p.numel() for p in net.parameters())
    output = f"{BC_CHECKPOINT.relative_to(PROJECT_ROOT).as_posix()}: encoder v{state['encoder_version']}, {params:,} params"
    assert state["encoder_version"] == BC_ENCODER_VERSION, f"{output}; expected encoder v{BC_ENCODER_VERSION}"
    assert params == BC_PARAMS, f"{output}; expected {BC_PARAMS:,} params"
    return output


def check_gitignore(ctx: Context) -> str:
    """Report outputs aren't git-ignored, while data/, checkpoints/ and the server still are."""
    #--no-index tests the rules themselves, whether or not the paths are tracked.
    #Exit code 0 means some paths are ignored, 1 means none are, anything else is an error
    result = subprocess.run(["git", "check-ignore", "--no-index", *NOT_IGNORED, *STILL_IGNORED],
                            cwd=PROJECT_ROOT, capture_output=True, text=True)
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git check-ignore failed: {result.stderr.strip()}")
    ignored = set(result.stdout.split())
    wrongly_ignored = [p for p in NOT_IGNORED if p in ignored]
    wrongly_visible = [p for p in STILL_IGNORED if p not in ignored]
    assert not wrongly_ignored, f"ignored but should be committed: {wrongly_ignored}"
    assert not wrongly_visible, f"should still be ignored: {wrongly_visible}"
    return f"{len(NOT_IGNORED)} output paths visible, {len(STILL_IGNORED)} private or log paths ignored"


def check_teams(ctx: Context) -> str:
    """Every team in teams/splits.json passes the pinned validator and parses to 6 Pokémon with 4 moves."""
    from poke_env.teambuilder import Teambuilder

    from pokebot.teams import load_team, team_set, validate_team

    paths = team_set("all")
    assert len(paths) == len(set(paths)), "a team is listed twice in teams/splits.json"
    problems, lines = [], []
    for path in paths:
        errors = validate_team(path)
        mons = Teambuilder.parse_showdown_team(load_team(path))
        moves = [len(m.moves) for m in mons]
        lines.append(f"{path.name}: {'valid' if not errors else 'INVALID'}, {len(mons)} Pokemon, moves {moves}")
        if errors:
            problems.append(f"{path.name}: {'; '.join(errors)}")
        if len(mons) != 6 or any(n != 4 for n in moves):
            problems.append(f"{path.name}: parsed to {len(mons)} Pokemon with moves {moves}")
    assert not problems, "\n".join(problems)
    return "\n".join([f"{len(paths)} teams valid for gen9ou, 6 Pokemon with 4 moves each", *lines])


def showdown_paths(logs_dir: Path | None) -> dict:
    """Showdown's log paths (resolved Paths, plus Config.logsdir) in a node process with LOGS_DIR_VAR = *logs_dir*."""
    import shutil

    node = shutil.which("node")
    if node is None:
        raise RuntimeError("node is not on PATH")
    env = {k: v for k, v in os.environ.items() if k != LOGS_DIR_VAR}
    if logs_dir is not None:
        env[LOGS_DIR_VAR] = str(logs_dir)
    result = subprocess.run([node, "-e", SHOWDOWN_PATHS_JS], cwd=SHOWDOWN_DIR, env=env, capture_output=True,
                            text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"node exited {result.returncode}: {result.stderr.strip()[-500:]}")
    paths = json.loads(result.stdout.strip().splitlines()[-1])
    #Showdown resolves relative paths (e.g. the default "./logs/repl/") against its own folder
    return {k: v if v is None or k == "logsdir" else (SHOWDOWN_DIR / v).resolve() for k, v in paths.items()}


def start_script_logs_dir(port: int) -> Path:
    """
    The logs folder scripts/start_server gives a server on *port*, without starting one.

    Parameters
    ----------
    port : int
        The port the server would listen on.

    Returns
    -------
    Path
        The folder the start script prints with -PrintLogsDir (start_server.ps1 on Windows)
        or --print-logs-dir (start_server.sh elsewhere), resolved.
    """
    if os.name == "nt":
        script = SCRIPTS_DIR / "start_server.ps1"
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                   "-File", str(script), str(port), "-PrintLogsDir"]
    else:
        script = SCRIPTS_DIR / "start_server.sh"
        command = ["bash", str(script), str(port), "--print-logs-dir"]
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(f"{script.name} {port} exited {result.returncode}: "
                           f"{(result.stderr or result.stdout).strip()[-500:]}")
    return Path(result.stdout.strip().splitlines()[-1]).resolve()


def check_server_ports_isolated(ctx: Context) -> str:
    """Servers the start script puts on two ports write their logs, battle logs and REPL sockets to separate folders."""
    config = SHOWDOWN_DIR / "config" / "config.js"
    assert config.exists(), f"{config} is missing; run .\\scripts\\start_server.ps1 -SetupOnly"
    count = config.read_text(encoding="utf-8").count(LOGS_DIR_MARKER)
    assert count == 1, (f"config.js has the per-port logs line {count} times, expected once; "
                        f"run .\\scripts\\start_server.ps1 -SetupOnly")

    #Where the start script puts each port's logs: logs/ for 8000, logs/port-<port>/ for the rest
    shared = (SHOWDOWN_DIR / "logs").resolve()
    ports = (DEFAULT_SERVER_PORT, *ISOLATED_PORTS)
    dirs = {port: start_script_logs_dir(port) for port in ports}
    expected = {port: shared if port == DEFAULT_SERVER_PORT else shared / f"port-{port}" for port in ports}
    assert dirs == expected, f"start script logs folders {dirs}, expected {expected}"

    #Where Showdown itself writes, given what the start script sets (no env var on 8000)
    paths = {port: showdown_paths(None if port == DEFAULT_SERVER_PORT else d) for port, d in dirs.items()}
    assert paths[DEFAULT_SERVER_PORT]["logsdir"] is None, \
        f"without {LOGS_DIR_VAR}, Config.logsdir must stay unset: {paths[DEFAULT_SERVER_PORT]}"
    for port, d in dirs.items():
        for key in ("lastbattle", "battles", "repl"):
            assert paths[port][key].is_relative_to(d), f"port {port}: {key} at {paths[port][key]}, not in {d}"
    for key in ("lastbattle", "battles", "repl"):
        values = {paths[port][key] for port in ports}
        assert len(values) == len(ports), f"{key} is shared between servers: {values}"
    #A battle-log folder inside another port's would let one server's writes land in the other's
    battles = [paths[port]["battles"] for port in ports]
    nested = [(a, b) for a in battles for b in battles if a != b and a.is_relative_to(b)]
    assert not nested, f"battle-log folders nest: {nested}"

    lines = [f"port {port}: {d.relative_to(SHOWDOWN_DIR).as_posix()}/ (lastbattle.txt, battle logs, repl/)"
             for port, d in dirs.items()]
    return "\n".join([f"{len(ports)} ports, separate logs folders via {LOGS_DIR_VAR}", *lines,
                      "shared by design: config/ (one config.js), logs/errors.txt (append only)"])


def check_pokechamp_loader(ctx: Context) -> str:
    """load_pokechamp_results on the committed fixture: counts, win rate without timeouts/errors, Wilson CI, means."""
    from pokebot.eval.pokechamp import load_pokechamp_results

    results = load_pokechamp_results(POKECHAMP_FIXTURE_DIR)
    #serve/ holds PokéChamp's own logs, which are not agents
    assert sorted(results) == ["fixture-a", "fixture-b"], f"agents {sorted(results)}"
    a = results["fixture-a"]
    expected = {"wins": 3, "losses": 1, "ties": 1, "battles": 5, "timeouts": 1, "errors": 1,
                "model": "llama3.1:8b", "gpu": "NVIDIA GeForce RTX 5060 Laptop GPU"}
    wrong = {k: a[k] for k, v in expected.items() if a[k] != v}
    assert not wrong, f"fixture-a: {wrong}; expected {expected}"
    assert abs(a["win_rate"] - 0.6) < 1e-9, f"fixture-a win_rate {a['win_rate']}, expected 0.6 (3 of 5, ties not won)"
    #Wilson 95% interval for 3/5, worked out by hand
    assert all(abs(got - want) < 1e-3 for got, want in zip(a["ci95"], (0.2307, 0.8824))), f"ci95 {a['ci95']}"
    #Means over every line with a value, timeouts and errors included; the null latency is skipped
    assert abs(a["our_ms"] - 5.0) < 1e-9 and abs(a["pokechamp_ms"] - 25000.0) < 1e-9, \
        f"our_ms {a['our_ms']}, pokechamp_ms {a['pokechamp_ms']}; expected 5.0 and 25000.0"
    b = results["fixture-b"]
    assert (b["battles"], b["losses"], b["win_rate"]) == (1, 1, 0.0), f"fixture-b: {b}"
    return (f"fixture-a: {a['wins']}-{a['losses']}-{a['ties']} (+{a['timeouts']} timeout, {a['errors']} error), "
            f"win rate {a['win_rate']:.2f}, CI [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}]")


def run_eval_matrix(args: list[str], timeout_s: int) -> str:
    """Run scripts/eval_matrix.py with *args*; returns its output, raising if it exits nonzero."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "scripts/eval_matrix.py", *args], cwd=PROJECT_ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout_s)
    assert result.returncode == 0, f"eval_matrix.py exited {result.returncode}:\n{tail(result.stdout)}"
    return result.stdout


def report_section(text: str, start: str, end: str) -> str:
    """The part of a RESULTS.md between the headings starting with *start* and *end*."""
    return text[text.index(start):text.index(end)]


def table_rows(text: str) -> list[list[str]]:
    """The cells of every Markdown table row in *text* (header and separator rows included)."""
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.splitlines()
            if line.startswith("|")]


def check_eval_quick(ctx: Context) -> str:
    """eval_matrix.py --quick on port 8000 with two fake runs (copies of BC): every cell played and reported."""
    import shutil

    root = ctx.tmp / "eval_quick"
    checkpoints, out, pokechamp = root / "checkpoints", root / "out", root / "pokechamp"
    pokechamp.mkdir(parents=True)  #empty: no PokéChamp games
    config = json.loads(PPO_CONFIG.read_text(encoding="utf-8"))
    for run in EVAL_FAKE_RUNS:
        (checkpoints / run).mkdir(parents=True)
        shutil.copy(BC_CHECKPOINT, checkpoints / run / "best.pt")
        (checkpoints / run / "config.json").write_text(json.dumps({**config, "run": run, "finished": True}),
                                                      encoding="utf-8")
        (checkpoints / run / "log.csv").write_text("iteration,battles,hours\n0,256,0.01\n1,256,0.02\n",
                                                  encoding="utf-8")
    report = out / "RESULTS.md"
    output = run_eval_matrix(["--checkpoints-dir", str(checkpoints), "--out", str(out), "--parallel", "1",
                              "--base-port", str(SERVER_PORT), "--quick", "--pokechamp-dir", str(pokechamp),
                              "--report", str(report)], EVAL_QUICK_TIMEOUT_S)

    cells = sorted(p.stem for p in (out / "cells").glob("*.json"))
    elo = sorted(p.stem for p in (out / "elo").glob("*.json"))
    assert len(cells) == EVAL_MATRIX_CELLS, f"{len(cells)} matrix cells, expected {EVAL_MATRIX_CELLS}"
    assert elo == sorted(EVAL_ELO_CELLS), f"Elo cells {elo}, expected {sorted(EVAL_ELO_CELLS)}"
    assert (out / "cost" / "cpu.json").exists(), "no cost/cpu.json"
    text = report.read_text(encoding="utf-8")
    absent = [s for s in EVAL_SECTIONS if s not in text]
    assert not absent, f"RESULTS.md lacks sections {absent}"
    empty = [row for row in table_rows(text) if any("missing" in c for c in row)]
    assert not empty, f"RESULTS.md has unfilled table cells: {empty[:3]}"
    slide = table_rows(report_section(text, "## 1.", "## 2a."))[2:]
    assert [r[0] for r in slide] == ["BC only", "fake"], f"slide-12 rows {[r[0] for r in slide]}"
    assert all(r[-1] == "not run" for r in slide), f"PokéChamp column {[r[-1] for r in slide]}, expected not run"
    played = output.count("] DONE ")
    return f"{len(cells)} matrix + {len(elo)} Elo + 1 cost cells played ({played} this run), RESULTS.md complete"


def check_eval_report_only(ctx: Context) -> str:
    """eval_matrix.py --report-only on eval_quick's saved output plus the PokéChamp fixture: no battles, PokéChamp merged."""
    import shutil

    root = ctx.tmp / "eval_report_only"
    out, pokechamp = root / "out", root / "pokechamp"
    shutil.copytree(EVAL_FIXTURE_DIR, out)
    pokechamp.mkdir(parents=True)
    #The fixture's agents renamed to two of the evaluation's agents
    for source, agent in (("fixture-a.jsonl", "fake-s0"), ("fixture-b.jsonl", "bc")):
        lines = [json.loads(line) for line in (POKECHAMP_FIXTURE_DIR / source).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        (pokechamp / f"{agent}.jsonl").write_text("".join(json.dumps({**r, "agent": agent}) + "\n" for r in lines),
                                                  encoding="utf-8")
    saved = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    report = out / "RESULTS.md"
    output = run_eval_matrix(["--checkpoints-dir", str(root / "no-checkpoints"), "--out", str(out), "--report-only",
                              "--pokechamp-dir", str(pokechamp), "--report", str(report)], 600)

    assert "played 0 battles" in output, "--report-only did not say it played 0 battles"
    assert all(p.stat().st_mtime_ns == t for p, t in saved.items()), "--report-only changed a saved cell"
    text = report.read_text(encoding="utf-8")
    slide = {r[0]: r for r in table_rows(report_section(text, "## 1.", "## 2a."))[2:]}
    #fixture-a: 3 wins, 1 loss, 1 tie (timeout and error left out); fixture-b: 1 loss
    assert slide["fake"][-1].startswith("60.0%") and "n=5" in slide["fake"][-1], f"fake: {slide['fake'][-1]}"
    assert slide["BC only"][-1].startswith("0.0%") and "n=1" in slide["BC only"][-1], f"BC: {slide['BC only'][-1]}"
    elo_rows = {r[0] for r in table_rows(report_section(text, "## 3.", "## 4."))}
    assert "pokechamp" in elo_rows, "no PokéChamp row in the Elo table"
    elo = json.loads((out / "elo.json").read_text(encoding="utf-8"))
    attached = sorted(p["a"] for p in elo["pairs"] if p["b"] == "pokechamp")
    assert attached == ["bc[greedy]", "fake-s0[greedy]"], f"PokéChamp attached to {attached}"
    assert "pokechamp" in elo["ratings"], "PokéChamp has no Elo rating"
    #Section 7, from the fixture's cells: 2 recipes (BC, fake) x 3 bots x 2 modes, one comparison
    assert "## 7. Generalization" in text, "RESULTS.md lacks the generalization section"
    general = text[text.index("## 7."):]
    parts = [report_section(general, a, b) for a, b in (("### 7a.", "### 7b."), ("### 7b.", "### 7c."),
                                                       ("### 7c.", "### 7d."))] + [general[general.index("### 7d."):]]
    counts = [len(table_rows(p)) - 2 for p in parts]
    assert counts == [12, 12, 12, 6], f"generalization rows {counts}, expected [12, 12, 12, 6]"
    assert not [r for p in parts for r in table_rows(p) if any("missing" in c for c in r)], "section 7 has gaps"
    cells = {ts: json.loads((out / "cells" / f"bc__heuristic__{ts}__greedy.json").read_text(encoding="utf-8"))
             for ts in ("train", "heldout")}
    rate = {ts: c["wins"] / c["battles"] for ts, c in cells.items()}
    gap = 100 * (rate["train"] - rate["heldout"])
    row = next(r for r in table_rows(parts[0]) if r[:3] == ["BC only", "Heuristic", "greedy"])
    assert row[5] == f"{gap:+.1f}", f"BC heuristic greedy gap {row[5]}, expected {gap:+.1f}"
    directions = [r[-1] for r in table_rows(parts[3])[2:]]
    assert all(d == "kept" or d.startswith(("changes when leaving out ", "no direction")) for d in directions), \
        f"leave-one-out directions {directions}"
    return (f"PokéChamp column: fake {slide['fake'][-1]}; Elo pokechamp {elo['ratings']['pokechamp']:.0f} "
            f"(attached to {', '.join(attached)}); generalization section: {sum(counts)} rows, BC gap {row[5]}")


def run_script(args: list[str], timeout_s: int) -> subprocess.CompletedProcess:
    """Run a script from the repo root with this Python; its stdout and stderr together."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)


def check_ppo_seeds_config(ctx: Context) -> str:
    """ppo_seeds.py --check-only: a finished run with other --threads is skipped; another budget stops it."""
    root = ctx.tmp / "ppo_seeds_config"
    config = json.loads(PPO_CONFIG.read_text(encoding="utf-8"))
    run_dir = root / PPO_SEEDS_RUN
    run_dir.mkdir(parents=True)
    common = ["scripts/ppo_seeds.py", "--check-only", "--seeds", "0", "--recipes", "bcppo-sparse", "--out", str(root)]

    (run_dir / "config.json").write_text(json.dumps({**config, "threads": 8, "port": 8123}), encoding="utf-8")
    result = run_script(common, 300)
    assert result.returncode == 0, f"--threads 8 counted as a mismatch:\n{tail(result.stdout)}"
    assert f"{PPO_SEEDS_RUN}      finished, skip" in result.stdout, f"not skipped:\n{tail(result.stdout)}"

    (run_dir / "config.json").write_text(json.dumps({**config, "budget_battles": 10000}), encoding="utf-8")
    result = run_script(common, 300)
    assert result.returncode == 1, f"a 10000-battle run was not refused (exit {result.returncode})"
    assert "budget_battles 10000 (recipe wants 15000)" in result.stdout, f"unclear message:\n{tail(result.stdout)}"
    return "other threads/port: skipped as finished; budget 10000: refused with budget_battles named"


def check_overnight_dry(ctx: Context) -> str:
    """overnight.py --dry-run with a fake calibration rate: plan.json for 9 runs from 22:00, fitting 07:00 but not 01:00."""
    root = ctx.tmp / "overnight_dry"
    plans = {}
    for until in ("07:00", "01:00"):
        overnight = root / f"until-{until.replace(':', '')}"
        result = run_script(["scripts/overnight.py", "--dry-run", "--calibration-rate", str(OVERNIGHT_RATE),
                             "--now", "22:00", "--until", until, "--parallel", "2",
                             "--checkpoints-dir", str(root / "checkpoints"), "--overnight-dir", str(overnight),
                             "--eval-out", str(root / "eval")], 300)
        assert result.returncode == 0, f"--until {until}: exit {result.returncode}\n{tail(result.stdout)}"
        plans[until] = json.loads((overnight / "plan.json").read_text(encoding="utf-8"))
    assert not (root / "checkpoints").exists() or not any((root / "checkpoints").iterdir()), "a dry run trained"

    plan = plans["07:00"]
    names = [r["name"] for r in plan["runs"]["left"]]
    assert names == OVERNIGHT_RUNS, f"runs left {names}, expected seed-major {OVERNIGHT_RUNS}"
    assert abs(plan["run_hours"] - 15000 / OVERNIGHT_RATE / 3600) < 1e-3, f"run_hours {plan['run_hours']}"
    e = plan["eval"]
    assert (e["cells_total"], e["battles_total"]) == (OVERNIGHT_EVAL_CELLS, OVERNIGHT_EVAL_BATTLES), f"eval {e}"
    starts = [r["start"] for r in plan["runs"]["left"]]
    assert starts == sorted(starts) and starts[0].endswith("22:00"), f"run starts {starts}"
    finish = datetime.fromisoformat(plan["expected_finish"])
    assert datetime.fromisoformat(plan["now"]) < finish <= datetime.fromisoformat(plan["until"]), \
        f"finish {finish} not between now and until"
    assert plan["everything_fits"] and not plan["runs"]["left_out"], f"07:00 should fit: {plan['notes']}"

    short = plans["01:00"]
    assert not short["everything_fits"] and short["runs"]["left_out"], "01:00 should leave runs out"
    assert short["runs"]["left_out"] == names[-len(short["runs"]["left_out"]):], \
        f"left out {short['runs']['left_out']}: not the last runs of the queue"
    assert datetime.fromisoformat(short["launch_deadline"]) < datetime.fromisoformat(short["until"])
    return (f"9 runs, finish {finish:%H:%M} (fits 07:00); --until 01:00 leaves out "
            f"{len(short['runs']['left_out'])} runs; eval {e['cells_total']} cells, {e['battles_total']:,} battles")


def verify_figures(output: str, ctx: Context) -> tuple[bool, str]:
    """Pass if make_figures.py wrote every figure as a non-empty PNG."""
    pngs = [ctx.tmp / "figures" / f"{name}.png" for name in FIGURE_NAMES]
    present = [p for p in pngs if p.exists() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"]
    return len(present) == len(pngs), f"{len(present)}/{len(pngs)} PNGs from the committed results"


def verify_bc_strength(output: str, ctx: Context) -> tuple[bool, str]:
    """Pass if the BC model won at least BC_MIN_WINS of its 16 greedy battles."""
    result = json.loads((ctx.tmp / "bc_strength.json").read_text())["results"]["heuristic/greedy"]
    note = f"{result['wins']}/{result['battles']} wins"
    return result["battles"] == 16 and result["wins"] >= BC_MIN_WINS, note


def verify_heldout_smoke(output: str, ctx: Context) -> tuple[bool, str]:
    """Pass if all 16 held-out battles were played and the BC model won at least HELDOUT_MIN_WINS."""
    result = json.loads((ctx.tmp / "heldout_smoke.json").read_text())["results"]["random/greedy"]
    note = f"{result['wins']}/{result['battles']} wins on held-out teams"
    return result["battles"] == 16 and result["wins"] >= HELDOUT_MIN_WINS, note


#Checks
CHECKS = [
    Check("env", "offline", "scripts/check_env.py exits 0 (package versions, GPU, a tensor op)",
          command=["scripts/check_env.py"], timeout_s=120),
    Check("bc_loads", "offline",
          f"models/bc/bc-best/best.pt loads: encoder v{BC_ENCODER_VERSION}, {BC_PARAMS:,} params",
          function=check_bc_loads),
    Check("gitignore", "offline",
          "results/ and models/ppo/ are not git-ignored except generated logs; data/, checkpoints/ still are",
          function=check_gitignore),
    Check("teams", "offline", "every team in teams/splits.json passes the pinned validator, 6 Pokemon x 4 moves",
          function=check_teams),
    Check("server_ports_isolated", "offline",
          "start_server on ports 8000, 8003, 8004: separate lastbattle.txt, battle logs and REPL sockets per port",
          function=check_server_ports_isolated),
    Check("ppo_offline", "offline",
          "scripts/test_ppo.py --offline: masked math, GAE, rqid dedupe, critic warm-up, resume, shaped reward, "
          "golden update",
          command=["scripts/test_ppo.py", "--offline"], expect="All PPO offline tests passed.", timeout_s=600),
    Check("pokechamp_loader", "offline",
          "pokebot.eval.pokechamp on tests/fixtures/pokechamp: counts, timeouts/errors out of the win rate, "
          "Wilson CI, latency means",
          function=check_pokechamp_loader),
    Check("eval_report_only", "offline",
          "eval_matrix.py --report-only on tests/fixtures/eval_matrix + the PokéChamp fixture: no battles, "
          "PokéChamp column and Elo node (greedy), generalization section (gap, per team, leave one team out)",
          function=check_eval_report_only),
    Check("ppo_seeds_config", "offline",
          "ppo_seeds.py --check-only: a finished run with other --threads is skipped, another budget is refused",
          function=check_ppo_seeds_config),
    Check("overnight_dry", "offline",
          "overnight.py --dry-run --calibration-rate 5: plan.json for 9 runs fits 07:00, leaves runs out at 01:00",
          function=check_overnight_dry),
    Check("figures", "offline",
          "scripts/make_figures.py: the 8 report figures redraw from the committed results (into a temp folder)",
          command=lambda ctx: ["scripts/make_figures.py", "--out", str(ctx.tmp / "figures")],
          verify=verify_figures, timeout_s=300),
    Check("smoke", "server", "scripts/smoke_test.py: one random battle finishes",
          command=["scripts/smoke_test.py"], expect="Winner:", timeout_s=300),
    Check("actions", "server", "scripts/test_actions.py: every chosen action maps to a legal order",
          command=["scripts/test_actions.py"], expect="All chosen actions mapped to legal orders.",
          timeout_s=600),
    Check("parity", "server", "scripts/test_parity.py: live and replayed encodings match (20 battles quick, else 100)",
          command=lambda ctx: ["scripts/test_parity.py", "--n-battles", "20" if ctx.quick else "100"],
          expect="Live and replayed encodings match."),
    Check("bc_strength", "server", f"bc_play.py: bc-best wins >= {BC_MIN_WINS}/16 greedy vs the heuristic bot",
          command=lambda ctx: ["scripts/bc_play.py", "models/bc/bc-best/best.pt", "--opponents", "heuristic",
                               "--modes", "greedy", "--n-per-pair", "1", "--device", "cpu",
                               "--json", str(ctx.tmp / "bc_strength.json")],
          verify=verify_bc_strength, timeout_s=600),
    Check("heldout_smoke", "server",
          f"bc_play.py --team-set heldout: all 16 greedy battles vs random start, bc-best wins >= {HELDOUT_MIN_WINS}",
          command=lambda ctx: ["scripts/bc_play.py", "models/bc/bc-best/best.pt", "--team-set", "heldout",
                               "--opponents", "random", "--modes", "greedy", "--n-per-pair", "1", "--device", "cpu",
                               "--json", str(ctx.tmp / "heldout_smoke.json")],
          verify=verify_heldout_smoke, timeout_s=600),
    Check("ppo_smoke", "server",
          "scripts/test_ppo.py --online: 2-iteration PPO runs from BC (quick: only this), scratch, resume, cuda",
          command=lambda ctx: ["scripts/test_ppo.py", "--online", *(["--quick"] if ctx.quick else [])],
          expect="All PPO online tests passed."),
    Check("ppo_shaped_smoke", "server",
          "scripts/test_ppo.py --shaped: |Phi| <= 0.5 on 200 real states, a 64-battle --reward shaped run from BC",
          command=["scripts/test_ppo.py", "--shaped"], expect="All PPO shaped tests passed."),
    Check("eval_quick", "server",
          "eval_matrix.py --quick on port 8000, BC + fake-s0/fake-s1: 36 matrix, 4 Elo, 1 cost cell; RESULTS.md filled",
          function=check_eval_quick, timeout_s=EVAL_QUICK_TIMEOUT_S),
    Check("replay", "data", "scripts/bc/check_replay.py --n 200: dataset logs replay through poke-env",
          command=["scripts/bc/check_replay.py", "--n", "200"]),
    Check("labels", "data", "scripts/bc/spot_check.py --verify --n 200: extracted labels match the logs",
          command=["scripts/bc/spot_check.py", "--verify", "--n", "200"]),
]


#Running
@dataclass
class Outcome:
    """What happened when one check ran."""
    status: str  #"PASS", "FAIL" or "SKIP"
    seconds: float = 0.0
    note: str = ""
    output: str = ""


def server_is_up() -> bool:
    """True if something accepts connections on localhost:8000."""
    try:
        with socket.create_connection((SERVER_HOST, SERVER_PORT), timeout=3):
            return True
    except OSError:
        return False


def run_command(check: Check, ctx: Context) -> Outcome:
    """Run a command check with this Python and apply its pass rules."""
    args = check.command(ctx) if callable(check.command) else check.command
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        result = subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, env=env, timeout=check.timeout_s,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as e:
        output = e.output.decode("utf-8", "replace") if isinstance(e.output, bytes) else (e.output or "")
        return Outcome("FAIL", note=f"timed out after {check.timeout_s}s", output=output)

    output = result.stdout
    if result.returncode != 0:
        return Outcome("FAIL", note=f"exit code {result.returncode}", output=output)
    if check.expect and check.expect not in output:
        return Outcome("FAIL", note=f"output lacks {check.expect!r}", output=output)
    if check.verify:
        passed, note = check.verify(output, ctx)
        return Outcome("PASS" if passed else "FAIL", note=note, output=output)
    return Outcome("PASS", output=output)


def run_check(check: Check, ctx: Context) -> Outcome:
    """Run *check*, timing it. An exception fails the check and its traceback becomes the output."""
    start = time.perf_counter()
    try:
        if check.function:
            output = check.function(ctx)
            outcome = Outcome("PASS", note=output.splitlines()[0] if output else "", output=output)
        else:
            outcome = run_command(check, ctx)
    except Exception as e:
        outcome = Outcome("FAIL", note=f"{type(e).__name__}: {e}"[:120], output=traceback.format_exc())
    outcome.seconds = time.perf_counter() - start
    return outcome


def tail(text: str, n: int = TAIL_LINES) -> str:
    """The last *n* lines of *text*."""
    return "\n".join(text.rstrip().splitlines()[-n:])


def git_commit() -> str:
    """Short hash of HEAD, or "unknown" outside a git checkout."""
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags."""
    parser = argparse.ArgumentParser(description="Run the project's regression checks.")
    parser.add_argument("--offline", action="store_true",
                        help="only run the offline group, no server needed (default: all groups)")
    parser.add_argument("--quick", action="store_true",
                        help="shorter runs where a check offers one, e.g. 20 parity battles instead of 100 "
                             "(default: off)")
    parser.add_argument("--only", nargs="+", metavar="NAME",
                        help="only run these checks, by name (default: all)")
    parser.add_argument("--cpu-only", action="store_true",
                        help="hide the GPU from every check (CUDA_VISIBLE_DEVICES=-1), e.g. while PokéChamp uses it; "
                             "the cuda parts then report skipped (default: off)")
    parser.add_argument("--list", action="store_true", help="list the checks and exit (default: off)")
    args = parser.parse_args()

    names = [c.name for c in CHECKS]
    unknown = [n for n in args.only or [] if n not in names]
    if unknown:
        parser.error(f"--only: unknown check(s) {', '.join(unknown)}; choose from {', '.join(names)}")
    return args


#Entry Point
def main():
    args = parse_args()
    width = max(len(c.name) for c in CHECKS)  #name column of the tables
    if args.list:
        for c in CHECKS:
            print(f"{c.name:{width}s} {c.group:8s} {c.about}")
        return

    if args.cpu_only:
        #Before any check imports torch; subprocesses inherit it
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  #"" would unset it on Windows
        print("--cpu-only: the GPU is hidden from every check.\n")

    selected = [c for c in CHECKS
                if (not args.only or c.name in args.only) and (not args.offline or c.group == "offline")]
    assert all(c.group in GROUPS for c in selected)

    server = "not needed"
    if any(c.group == "server" for c in selected):
        server = "up" if server_is_up() else "down"
        if server == "down":
            print(f"No Showdown server on {SERVER_HOST}:{SERVER_PORT}. Start the server: .\\scripts\\start_server.ps1")
            print("Server checks will be SKIPPED.\n")

    outcomes: dict[str, Outcome] = {}
    with tempfile.TemporaryDirectory() as tmp:
        ctx = Context(quick=args.quick, tmp=Path(tmp))
        for i, check in enumerate(selected, 1):
            if check.group == "server" and server == "down":
                outcomes[check.name] = Outcome("SKIP", note="server not running")
                continue
            if check.group == "data" and not DATA_DIR.exists():
                outcomes[check.name] = Outcome("SKIP", note=f"no {DATA_DIR.relative_to(PROJECT_ROOT).as_posix()}")
                continue
            print(f"[{i}/{len(selected)}] {check.name} ...", flush=True)
            outcomes[check.name] = run_check(check, ctx)

    #Table, then the output of every failure
    print(f"\n{'Check':{width}s} {'Group':8s} {'Result':6s} {'Time':>8s}  Note")
    for check in selected:
        o = outcomes[check.name]
        print(f"{check.name:{width}s} {check.group:8s} {o.status:6s} {o.seconds:7.1f}s  {o.note}")
    failed = [c.name for c in selected if outcomes[c.name].status == "FAIL"]
    for name in failed:
        print(f"\n--- {name}: last {TAIL_LINES} lines of output ---")
        print(tail(outcomes[name].output))

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps({
        "time": datetime.now().isoformat(timespec="seconds"),
        "commit": git_commit(),
        "argv": sys.argv[1:],
        "python": sys.version.split()[0],
        "server": server,
        "cpu_only": args.cpu_only,
        "checks": [{"name": c.name, "group": c.group, "status": outcomes[c.name].status,
                    "seconds": round(outcomes[c.name].seconds, 1), "note": outcomes[c.name].note,
                    "output_tail": tail(outcomes[c.name].output)} for c in selected],
    }, indent=1), encoding="utf-8")

    counts = {s: sum(o.status == s for o in outcomes.values()) for s in ("PASS", "FAIL", "SKIP")}
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped. "
          f"Wrote {RESULTS_FILE.relative_to(PROJECT_ROOT).as_posix()}")

    #A missing server is a failure unless only the offline group was asked for
    if failed or (server == "down" and not args.offline):
        sys.exit(1)


if __name__ == "__main__":
    main()
