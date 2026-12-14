"""
The unattended overnight job: servers, calibration, plan, PPO training, evaluation, results.

Launched once before bed, in a standalone PowerShell window, it:

    1. checks the PPO runs' configs (scripts/ppo_seeds.py --check-only),
    2. checks ports --base-port .. --base-port+N-1 are free, then starts --parallel
       Showdown servers there one at a time with scripts/start_server.ps1 <port>
       (each listening before the next starts, so each keeps its own logs folder),
       and restarts any that dies,
    3. calibrates for about --calibrate-seconds: training battles/s if any run is
       left, else evaluation battles/s, and writes the plan to <overnight>/plan.json
       (runs left, cells left, expected finish vs --until, what will likely be left
       out); --dry-run stops here,
    4. trains what's left with scripts/ppo_seeds.py, launching no run once the time
       left is less than one run plus the estimated evaluation,
    5. evaluates every finished run with scripts/eval_matrix.py into the folder
       chosen at launch (results/<date>, kept in plan.json, so a night that crosses
       midnight stays in one folder),
    6. at the end, and on failure, copies every finished run's config.json and
       log.csv to results/runs/, checks with git check-ignore that nothing it wrote
       for the report (results/runs/, the evaluation folder, RESULTS.md) is
       ignored, prints the git commands, and stops only the servers it started.
       Its own folder (<overnight>) and the evaluation's logs/ folder are local
       logs, git-ignored on purpose, so they are neither checked nor added.

It keeps Windows awake, logs with timestamps to <overnight>/overnight.log and
rewrites <overnight>/status.txt every minute. It never waits for input and is
safe to re-run: finished runs and evaluation cells are skipped. The exit code is
nonzero if anything failed; the failures are listed at the end.

--quick runs the whole pipeline tiny (2 runs of 64 battles, eval_matrix --quick)
in a temp folder on ports 8003+, in about 10 minutes, without touching
checkpoints/ppo or results/.

From the repo root, in a standalone PowerShell window:
    .venv\\Scripts\\python.exe scripts/overnight.py --parallel 2 --base-port 8003 --until 07:00
    .venv\\Scripts\\python.exe scripts/overnight.py --dry-run
    .venv\\Scripts\\python.exe scripts/overnight.py --quick
"""

import argparse
import contextlib
import csv
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CHECKPOINTS = PROJECT_ROOT / "checkpoints" / "ppo"
TEAM_SPLITS = PROJECT_ROOT / "teams" / "splits.json"
QUICK_ROOT = Path(tempfile.gettempdir()) / "pokebot-overnight-quick"

#Lets this script import ppo_seeds (its recipes and log reader) from scripts/
sys.path.insert(0, str(SCRIPTS_DIR))

import ppo_seeds  # noqa: E402

#Constants
MIN_PORT = 8003  #8000: sessions, 8001: tests, 8002: PokéChamp
LISTENING = "now listening"
SERVER_START_TIMEOUT_S = 600  #the first start may run npm install
MONITOR_EVERY_S = 10
SERVER_DOWN_RESTART_S = 30  #a live process whose port stays closed this long is restarted
STATUS_EVERY_S = 60
RUN_STARTUP_S = 60  #loading a run and its players, added to each run's estimate
EVAL_STARTUP_S = 120
#Speeds assumed when not measured (README "PPO Training" and "Evaluation"): training with two runs at once,
#evaluation on one server
ASSUMED_TRAIN_RATE = 5.0  #battles/s per run
ASSUMED_EVAL_RATE = 11.0  #battles/s per server
COST_RATE = 1.0           #battles/s of eval_matrix's cost cell (one battle at a time)
#Mirror eval_matrix.py's plan (keep in sync): bots, team sets, modes, minimum battles per cell
EVAL_BOTS = ("random", "maxpower", "heuristic")
EVAL_TEAM_SETS = ("heldout", "train")
EVAL_MODES = ("greedy", "sampled")
MATRIX_MIN_BATTLES, ELO_MIN_BATTLES, COST_MIN_BATTLES = 400, 200, 64
#--quick: 2 tiny runs
QUICK_RECIPES = ("bcppo-sparse", "scratch-sparse")
QUICK_BUDGET, QUICK_BATTLES_PER_ITER = 64, 32
QUICK_CALIBRATE_S = 45

#Windows SetThreadExecutionState flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


#Helpers
def port_is_up(port: int) -> bool:
    """True if something accepts connections on localhost:*port*."""
    try:
        with socket.create_connection(("localhost", port), timeout=3):
            return True
    except OSError:
        return False


def portable(path: Path) -> str:
    """*path* relative to the repo (forward slashes) if inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def hhmm(t: datetime) -> str:
    """A time as weekday and clock, e.g. Mon 07:00."""
    return t.strftime("%a %H:%M")


def write_json(path: Path, data: dict):
    """Write *data* as JSON atomically (temp file, then rename)."""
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


def kill_tree(proc: subprocess.Popen):
    """Stop *proc* and everything it started (the server script's node child too)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        import signal
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=30)
    if proc.poll() is None:
        proc.kill()


@contextlib.contextmanager
def temp_dir(prefix: str) -> Iterator[Path]:
    """
    A temporary folder, removed afterwards with retries.

    A killed run's interpreter (started by the venv's python.exe launcher) can
    hold its files open for a moment after the launcher has exited, so a plain
    TemporaryDirectory cleanup fails with WinError 32.
    """
    path = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield path
    finally:
        for _ in range(30):
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                break
            time.sleep(1)


def new_group() -> dict:
    """Popen flags that put a child in its own process group, so Ctrl+C here doesn't reach it."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Keep Windows from sleeping while this runs (restored on exit); a no-op elsewhere."""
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


def parse_now(text: str) -> datetime:
    """--now: HH:MM is today at that time; an ISO date-time is taken as is."""
    if len(text) <= 5 and ":" in text:
        h, m = (int(x) for x in text.split(":"))
        return datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    return datetime.fromisoformat(text)


def parse_clock(text: str, now: datetime) -> datetime:
    """HH:MM -> the next such time after *now*; an ISO date-time is taken as is."""
    if len(text) <= 5 and ":" in text:
        h, m = (int(x) for x in text.split(":"))
        t = now.replace(hour=h, minute=m, second=0, microsecond=0)
        return t if t > now else t + timedelta(days=1)
    return datetime.fromisoformat(text)


class Log:
    """Timestamped lines to stdout and <overnight>/overnight.log."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str):
        line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {message}"
        with self.lock:
            print(line, flush=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def run_logged(command: list[str], log: Log, prefix: str = "") -> int:
    """Run *command* from the repo root, every output line through *log*; returns the exit code."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    log(f"$ {' '.join(Path(c).name if c == sys.executable else c for c in command)}")
    proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    try:
        for line in proc.stdout:
            if " - WARNING - " not in line and " - INFO - " not in line:
                log(prefix + line.rstrip())
        return proc.wait()
    except BaseException:
        #Ctrl+C reaches the child too: give it time to save (ppo_train writes last.pt) before stopping it
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=60)
        kill_tree(proc)
        raise


#Servers
class ServerManager:
    """Showdown servers this script started (only those), one per port, restarted if they die."""

    def __init__(self, ports: list[int], log_dir: Path, log: Log):
        self.ports = ports
        self.log_dir = log_dir
        self.log = log
        self.procs: dict[int, subprocess.Popen] = {}
        self.restarts = {p: 0 for p in ports}
        self.down_since: dict[int, float] = {}
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.monitor_thread = None

    def command(self, port: int) -> list[str]:
        """scripts/start_server.ps1 <port> (start_server.sh off Windows), which sets the per-port logs folder."""
        if os.name == "nt":
            return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(SCRIPTS_DIR / "start_server.ps1"), str(port)]
        return ["bash", str(SCRIPTS_DIR / "start_server.sh"), str(port)]

    def start(self, port: int):
        """Start the server on *port* and wait for "now listening" (raises if it doesn't come)."""
        listening = threading.Event()
        log_file = (self.log_dir / f"server-{port}.log").open("a", encoding="utf-8")
        log_file.write(f"--- {datetime.now().isoformat(timespec='seconds')}: starting ---\n")
        proc = subprocess.Popen(self.command(port), cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, errors="replace",
                                **new_group())
        self.procs[port] = proc

        def pump():
            """Copy the server's console to its log file and watch for the listening line."""
            for line in proc.stdout:
                log_file.write(line)
                log_file.flush()
                if LISTENING in line:
                    listening.set()
            log_file.close()
        threading.Thread(target=pump, daemon=True).start()

        end = time.monotonic() + SERVER_START_TIMEOUT_S
        while not listening.wait(1):
            if proc.poll() is not None:
                raise RuntimeError(f"server {port} exited with code {proc.returncode} before listening; "
                                   f"see {portable(self.log_dir / f'server-{port}.log')}")
            if time.monotonic() > end:
                kill_tree(proc)
                raise RuntimeError(f"server {port} not listening after {SERVER_START_TIMEOUT_S // 60} min")
        self.log(f"Server {port} is listening (logs: pokemon-showdown/logs/port-{port}/, console: "
                 f"{portable(self.log_dir / f'server-{port}.log')})")

    def start_all(self):
        """Start every server, one at a time, then watch them."""
        for port in self.ports:
            self.log(f"Starting server {port} ...")
            self.start(port)
        self.monitor_thread = threading.Thread(target=self.monitor, daemon=True)
        self.monitor_thread.start()

    def monitor(self):
        """Restart a server whose process died or whose port stayed closed for SERVER_DOWN_RESTART_S."""
        while not self.stopping.wait(MONITOR_EVERY_S):
            for port in self.ports:
                with self.lock:
                    if self.stopping.is_set():
                        return
                    proc = self.procs.get(port)
                    reason = None
                    if proc is None or proc.poll() is not None:
                        reason = f"exited with code {None if proc is None else proc.returncode}"
                    elif not port_is_up(port):
                        first = self.down_since.setdefault(port, time.monotonic())
                        if time.monotonic() - first >= SERVER_DOWN_RESTART_S:
                            reason = f"not accepting connections for {SERVER_DOWN_RESTART_S} s"
                    else:
                        self.down_since.pop(port, None)
                    if reason is None:
                        continue
                    self.log(f"Server {port} {reason}; restarting it")
                    if proc is not None:
                        kill_tree(proc)
                    self.down_since.pop(port, None)
                    self.restarts[port] += 1
                    try:
                        self.start(port)
                    except Exception as e:  # noqa: BLE001
                        self.log(f"Restarting server {port} failed: {e}; trying again in {MONITOR_EVERY_S} s")

    def describe(self) -> str:
        """One line for status.txt: each server up, DOWN or stopped, with its restart count."""
        parts = []
        for port in self.ports:
            proc = self.procs.get(port)
            up = proc is not None and proc.poll() is None and port_is_up(port)
            state = "stopped" if self.stopping.is_set() else "up" if up else "DOWN"
            parts.append(f"{port} {state} ({self.restarts[port]} restarts)")
        return ", ".join(parts)

    def stop_all(self):
        """Stop the servers this script started (and nothing else)."""
        self.stopping.set()
        with self.lock:
            for port, proc in self.procs.items():
                kill_tree(proc)
                self.log(f"Stopped server {port}")


#Estimates
def n_per_pair(min_battles: int, n_teams: int, quick: bool) -> int:
    """As eval_matrix.py: battles per team pair so a cell has at least *min_battles* (1 with --quick)."""
    return 1 if quick else max(1, math.ceil(min_battles / n_teams ** 2))


def eval_cells(run_names: list[str], quick: bool) -> list[dict]:
    """The cells eval_matrix.py will plan for BC plus *run_names* (id and battles), mirroring its plan."""
    splits = json.loads(TEAM_SPLITS.read_text(encoding="utf-8"))
    n_teams = {ts: len(splits[ts]) for ts in EVAL_TEAM_SETS}
    agents = ["bc", *sorted(run_names)]
    cells = []
    for agent in agents:
        for bot in EVAL_BOTS:
            for ts in EVAL_TEAM_SETS:
                for mode in EVAL_MODES:
                    per = n_per_pair(MATRIX_MIN_BATTLES, n_teams[ts], quick)
                    cells.append({"id": f"cells/{agent}__{bot}__{ts}__{mode}", "n_per_pair": per,
                                  "battles": per * n_teams[ts] ** 2})
    #Elo: BC plus the lowest seed of each recipe
    by_recipe: dict[str, tuple[int, str]] = {}
    for name in run_names:
        recipe, seed = name.rsplit("-s", 1)
        by_recipe[recipe] = min(by_recipe.get(recipe, (int(seed), name)), (int(seed), name))
    elo = ["bc", *(by_recipe[r][1] for r in sorted(by_recipe))]
    pairs = [(a, b) for i, a in enumerate(EVAL_BOTS) for b in EVAL_BOTS[i + 1:]]
    pairs += [(a, b) for i, a in enumerate(elo) for b in elo[i + 1:]]
    per = n_per_pair(ELO_MIN_BATTLES, n_teams["heldout"], quick)
    cells += [{"id": f"elo/{a}__{b}", "n_per_pair": per, "battles": per * n_teams["heldout"] ** 2} for a, b in pairs]
    per = n_per_pair(COST_MIN_BATTLES, n_teams["heldout"], quick)
    cells.append({"id": "cost/cpu", "n_per_pair": per, "battles": per * n_teams["heldout"] ** 2})
    return cells


def eval_estimate(run_names: list[str], eval_out: Path, quick: bool, rate: float) -> dict:
    """Cells and battles the evaluation still has to play in *eval_out*, and the hours it should take at *rate*."""
    cells = eval_cells(run_names, quick)
    left = []
    for cell in cells:
        data = read_json(eval_out / f"{cell['id']}.json")
        if data is None or data.get("n_per_pair", 0) < cell["n_per_pair"]:
            left.append(cell)
    cost = sum(c["battles"] for c in left if c["id"].startswith("cost/"))
    play = sum(c["battles"] for c in left) - cost
    seconds = (play / rate + cost / COST_RATE + EVAL_STARTUP_S) if left else 0.0
    return {"agents": 1 + len(run_names), "cells_total": len(cells), "cells_left": len(left),
            "battles_total": sum(c["battles"] for c in cells), "battles_left": play + cost, "hours": seconds / 3600}


def simulate(runs: list[dict], lanes: int, rate: float, start: datetime, launch_deadline: datetime) -> dict:
    """
    When each run would start and end, *lanes* at a time in queue order, as ppo_seeds.py launches them.

    Returns
    -------
    dict
        "scheduled" (name, start, end), "left_out" (names that would start after *launch_deadline*), "end".
    """
    free = [start] * lanes
    scheduled, left_out = [], []
    for run in runs:
        k = free.index(min(free))
        t = free[k]
        if t > launch_deadline:
            left_out.append(run["name"])
            continue
        end = t + timedelta(seconds=run["remaining"] / rate + RUN_STARTUP_S)
        free[k] = end
        scheduled.append({"name": run["name"], "start": t, "end": end})
    return {"scheduled": scheduled, "left_out": left_out, "end": max([s["end"] for s in scheduled], default=start)}


#Overnight
class Overnight:
    """One overnight job: paths, servers, phases, status and the final report."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.quick = args.quick
        root = QUICK_ROOT if self.quick else PROJECT_ROOT
        self.results = root / "results"
        self.checkpoints = (args.checkpoints_dir or root / "checkpoints" / "ppo").resolve()
        self.overnight = (args.overnight_dir or self.results / "overnight").resolve()
        self.runs_dir = self.results / "runs"
        self.report = self.results / "RESULTS.md"
        self.ports = [args.base_port + k for k in range(args.parallel)]
        self.log = Log(self.overnight / "overnight.log")
        self.ppo_status = self.overnight / "ppo_status.json"
        self.started = datetime.now()
        self.phase = "starting"
        self.failures: list[str] = []
        self.servers: ServerManager | None = None
        self.plan: dict | None = None
        self.eval_out: Path | None = None
        self.train_rate = ASSUMED_TRAIN_RATE
        self.eval_rate = ASSUMED_EVAL_RATE * args.parallel
        self.status_stop = threading.Event()

    #Paths and flags
    def seeds_flags(self) -> list[str]:
        """Flags passed through to ppo_seeds.py."""
        flags = ["--seeds", *map(str, self.args.seeds), "--out", str(self.checkpoints)]
        if self.args.all_rewards:
            flags.append("--all-rewards")
        if self.quick:
            flags += ["--recipes", *QUICK_RECIPES, "--budget-battles", str(QUICK_BUDGET),
                      "--battles-per-iter", str(QUICK_BATTLES_PER_ITER)]
        return flags

    def choose_eval_out(self) -> Path:
        """
        The evaluation folder, decided once here and kept in plan.json.

        --eval-out if given; else the previous plan's folder if that night didn't
        finish (summary.json says otherwise) and was planned within a day; else
        results/<today>.
        """
        if self.args.eval_out:
            return self.args.eval_out.resolve()
        previous = read_json(self.overnight / "plan.json")
        summary = read_json(self.overnight / "summary.json")
        if previous and not previous.get("dry_run_only") and previous.get("quick") == self.quick:
            created = datetime.fromisoformat(previous["created"])
            unfinished = not (summary and summary.get("ok") and summary.get("eval_out") == previous["eval_out"])
            if unfinished and datetime.now() - created < timedelta(days=1):
                self.log(f"Re-using the unfinished evaluation folder of the plan from {previous['created']}")
                path = Path(previous["eval_out"])
                return path if path.is_absolute() else PROJECT_ROOT / path
        return self.results / datetime.now().strftime("%Y-%m-%d")

    #Runs
    def check_runs(self) -> list[dict]:
        """Every run's state from ppo_seeds.py --check-only (exits on a config mismatch)."""
        code = run_logged([sys.executable, str(SCRIPTS_DIR / "ppo_seeds.py"), "--check-only", *self.seeds_flags(),
                           "--status-json", str(self.ppo_status)], self.log, "  ")
        if code != 0:
            raise SystemExit("ppo_seeds.py --check-only failed (see above); nothing was started")
        status = read_json(self.ppo_status)
        return [{"name": name, "state": "finished" if s["state"] == "skipped" else "left",
                 "battles_done": s["battles_done"], "budget": s["budget"],
                 "remaining": max(0, s["budget"] - s["battles_done"])} for name, s in status["runs"].items()]

    #Calibration
    def calibrate_training(self, runs_left: list[dict]) -> float:
        """Battles/s of one run with --parallel playing at once: temporary runs of the first recipe left."""
        recipe = runs_left[0]["name"].rsplit("-s", 1)[0]
        seconds = self.args.calibrate_seconds
        self.log(f"Calibrating training for about {seconds} s: {len(self.ports)} temporary {recipe} runs at once")
        with temp_dir("pokebot-calibrate-") as tmp:
            ns = SimpleNamespace(budget_battles=10 ** 6, threads=4, out=Path(tmp),
                                 battles_per_iter=QUICK_BATTLES_PER_ITER if self.quick else 256)
            procs = []
            for k, port in enumerate(self.ports):
                argv = ppo_seeds.train_args(recipe, 100 + k, ns)
                out = (Path(tmp) / f"calibrate-{port}.log").open("w", encoding="utf-8")
                procs.append((subprocess.Popen([sys.executable, str(SCRIPTS_DIR / "ppo_train.py"), *argv,
                                                "--port", str(port)], cwd=PROJECT_ROOT, stdout=out,
                                               stderr=subprocess.STDOUT), out, Path(tmp) / f"{recipe}-s{100 + k}"))
            start = time.monotonic()
            rates: list[float] = []
            try:
                while True:
                    time.sleep(5)
                    rates = []
                    for _, _, run_dir in procs:
                        log = run_dir / "log.csv"
                        if log.exists():
                            with log.open(newline="", encoding="utf-8") as f:
                                rates += [float(r["battles_per_s"]) for r in csv.DictReader(f)]
                    elapsed = time.monotonic() - start
                    every_run = all((d / "log.csv").exists() and ppo_seeds.battles_done(d) > 0 for _, _, d in procs)
                    if (elapsed >= seconds and every_run) or elapsed >= 2 * seconds + 120:
                        break
                    if all(p.poll() is not None for p, _, _ in procs):
                        break
            finally:
                for proc, out, _ in procs:
                    kill_tree(proc)
                    out.close()
        if not rates:
            self.log(f"Calibration finished no iteration; assuming {ASSUMED_TRAIN_RATE} battles/s per run")
            return ASSUMED_TRAIN_RATE
        rate = sum(rates) / len(rates)
        self.log(f"Training: {rate:.2f} battles/s per run with {len(self.ports)} at once "
                 f"({len(rates)} iterations measured)")
        return rate

    def calibrate_eval(self, finished: list[str]) -> float:
        """Battles/s of eval_matrix.py on all servers: --quick evaluations of BC plus one finished run, in temp folders."""
        seconds = self.args.calibrate_seconds
        self.log(f"Calibrating evaluation for about {seconds} s (eval_matrix --quick in a temp folder)")
        battles, busy = 0, 0.0
        with temp_dir("pokebot-calibrate-") as tmp:
            checkpoints = Path(tmp) / "checkpoints"
            checkpoints.mkdir()
            if finished:
                src, dst = self.checkpoints / finished[0], checkpoints / finished[0]
                dst.mkdir()
                for name in ("best.pt", "config.json", "log.csv"):
                    if (src / name).exists():
                        shutil.copy2(src / name, dst / name)
            start, k = time.monotonic(), 0
            while time.monotonic() - start < seconds and k < 10:
                out = Path(tmp) / f"out-{k}"
                t0 = time.time()
                code = run_logged([sys.executable, str(SCRIPTS_DIR / "eval_matrix.py"), "--checkpoints-dir",
                                   str(checkpoints), "--out", str(out), "--parallel", str(len(self.ports)),
                                   "--base-port", str(self.ports[0]), "--quick", "--cells-at-once", "2",
                                   "--report", str(out / "RESULTS.md"), "--runs-dir", str(Path(tmp) / "runs"),
                                   "--pokechamp-dir", str(Path(tmp) / "pokechamp")], self.log, "  calibrate: ")
                files = [p for d in ("cells", "elo") for p in (out / d).glob("*.json")]
                if files:
                    battles += sum(read_json(p).get("battles", 0) for p in files)
                    busy += max(p.stat().st_mtime for p in files) - t0
                if code != 0 and not files:
                    break
                k += 1
        if battles == 0 or busy <= 0:
            rate = ASSUMED_EVAL_RATE * len(self.ports)
            self.log(f"Evaluation calibration played nothing; assuming {rate:g} battles/s")
            return rate
        rate = battles / busy
        self.log(f"Evaluation: {rate:.1f} battles/s on {len(self.ports)} servers ({battles:,} battles measured)")
        return rate

    def calibrate(self, runs: list[dict], left: list[dict]) -> dict:
        """Measure training speed if runs are left, else evaluation speed; a failure falls back to the assumed speed."""
        seconds = self.args.calibrate_seconds
        try:
            if left:
                self.train_rate = self.calibrate_training(left)
                return {"train_source": f"measured ({seconds} s)",
                        "eval_source": f"assumed {ASSUMED_EVAL_RATE:g}/s per server"}
            self.eval_rate = self.calibrate_eval([r["name"] for r in runs])
            return {"train_source": "not needed", "eval_source": f"measured ({seconds} s)"}
        except Exception as e:  # noqa: BLE001
            self.log(f"Calibration failed ({type(e).__name__}: {e}); planning with the assumed speeds")
            self.log(traceback.format_exc())
            return {"train_source": f"assumed {ASSUMED_TRAIN_RATE:g}/s per run (calibration failed)",
                    "eval_source": f"assumed {ASSUMED_EVAL_RATE:g}/s per server (calibration failed)",
                    "error": f"{type(e).__name__}: {e}"}

    #Plan
    def make_plan(self, runs: list[dict], now: datetime, until: datetime, calibration: dict) -> dict:
        """The plan: runs left, cells left, expected finish vs --until, what will likely be left out."""
        finished = [r["name"] for r in runs if r["state"] == "finished"]
        left = [r for r in runs if r["state"] == "left"]
        budget = max([r["budget"] for r in runs], default=0)
        run_s = budget / self.train_rate + RUN_STARTUP_S
        eval_all = eval_estimate([r["name"] for r in runs], self.eval_out, self.quick, self.eval_rate)
        launch_deadline = until - timedelta(seconds=run_s, hours=eval_all["hours"])
        sim = simulate(left, len(self.ports), self.train_rate, now, launch_deadline)
        will_finish = finished + [s["name"] for s in sim["scheduled"]]
        evaluation = eval_estimate(will_finish, self.eval_out, self.quick, self.eval_rate)
        finish = sim["end"] + timedelta(hours=evaluation["hours"])
        notes = [f"calibration failed ({calibration['error']}); speeds are assumed"] if "error" in calibration else []
        if sim["left_out"]:
            notes.append(f"{len(sim['left_out'])} runs would start after the launch deadline "
                         f"{hhmm(launch_deadline)} and will likely be left out: {', '.join(sim['left_out'])}")
        if finish > until:
            notes.append(f"expected to finish {(finish - until).total_seconds() / 60:.0f} min after --until "
                         f"({hhmm(until)})")
        return {
            "created": datetime.now().isoformat(timespec="seconds"), "now": now.isoformat(timespec="seconds"),
            "until": until.isoformat(timespec="seconds"), "quick": self.quick, "dry_run_only": self.args.dry_run,
            "parallel": len(self.ports), "ports": self.ports, "eval_out": portable(self.eval_out),
            "checkpoints_dir": portable(self.checkpoints),
            "calibration": {**calibration, "train_battles_per_s_per_run": round(self.train_rate, 3),
                            "eval_battles_per_s": round(self.eval_rate, 3)},
            "runs": {"total": len(runs), "finished": finished,
                     "left": [{"name": r["name"], "remaining_battles": r["remaining"],
                               **{k: s[k].isoformat(timespec="minutes") for s in sim["scheduled"]
                                  if s["name"] == r["name"] for k in ("start", "end")}} for r in left],
                     "left_out": sim["left_out"]},
            "run_hours": round(budget / self.train_rate / 3600, 3) if budget else 0.0,
            "training_hours": round((sim["end"] - now).total_seconds() / 3600, 3),
            "launch_deadline": launch_deadline.isoformat(timespec="seconds"),
            "eval": {**evaluation, "hours": round(evaluation["hours"], 3)},
            "expected_finish": finish.isoformat(timespec="seconds"),
            "fits": finish <= until, "everything_fits": finish <= until and not sim["left_out"],
            "slack_minutes": round((until - finish).total_seconds() / 60), "notes": notes,
        }

    def print_plan(self, plan: dict):
        """Log the plan: calibration, runs left, cells left, expected finish and what may be left out."""
        cal = plan["calibration"]
        lines = [f"Plan ({portable(self.overnight / 'plan.json')}):",
                 "  Speed: training " + (f"{cal['train_battles_per_s_per_run']:.2f} battles/s per run "
                                         f"({cal['train_source']})" if plan["runs"]["left"] else "not needed")
                 + f", evaluation {cal['eval_battles_per_s']:.1f} battles/s ({cal['eval_source']})",
                 f"  Runs: {len(plan['runs']['finished'])} of {plan['runs']['total']} finished, "
                 f"{len(plan['runs']['left'])} left"
                 + (f" (one run about {plan['run_hours']:.2f} h)" if plan["runs"]["left"] else "")]
        for r in plan["runs"]["left"]:
            when = f"{r['start'][11:]} -> {r['end'][11:]}" if "start" in r else "left out"
            lines.append(f"    {r['name']:20s} {r['remaining_battles']:>6,} battles  {when}")
        e = plan["eval"]
        lines += [f"  Evaluation folder: {plan['eval_out']}",
                  f"  Evaluation: {e['cells_left']} of {e['cells_total']} cells left ({e['battles_left']:,} battles, "
                  f"about {e['hours']:.2f} h) for {e['agents']} agents",
                  f"  No run starts after {datetime.fromisoformat(plan['launch_deadline']).strftime('%a %H:%M')}",
                  f"  Expected finish {datetime.fromisoformat(plan['expected_finish']).strftime('%a %H:%M')} vs "
                  f"--until {datetime.fromisoformat(plan['until']).strftime('%a %H:%M')}: "
                  + ("everything fits" if plan["everything_fits"] else "NOT everything fits")]
        lines += [f"  Note: {n}" for n in plan["notes"]]
        for line in lines:
            self.log(line)

    #Status
    def run_states(self) -> dict:
        """Run name -> (state, battles done, budget, port) from ppo_seeds' status file and the live log.csv."""
        status = read_json(self.ppo_status) or {"runs": {}}
        out = {}
        for name, s in status["runs"].items():
            done = s["battles_done"]
            if s["state"] in ("running", "retrying"):
                with contextlib.suppress(Exception):
                    done = ppo_seeds.battles_done(self.checkpoints / name)
            out[name] = {"state": "finished" if s["state"] == "skipped" else s["state"], "done": done,
                         "budget": s["budget"], "port": s.get("port")}
        return out

    def eta(self, states: dict) -> datetime | None:
        """Expected finish from now, from what's left of training and evaluation."""
        if self.plan is None:
            return None
        now = datetime.now()
        names = [n for n, s in states.items() if s["state"] in ("finished", "done")]
        if self.phase == "training":
            left = sorted(({"name": n, "remaining": max(0, s["budget"] - s["done"])} for n, s in states.items()
                           if s["state"] in ("pending", "running", "retrying")),
                          key=lambda r: states[r["name"]]["state"] == "pending")
            sim = simulate(left, len(self.ports), self.train_rate, now,
                           datetime.fromisoformat(self.plan["launch_deadline"]))
            names += [s["name"] for s in sim["scheduled"]]
            return sim["end"] + timedelta(hours=eval_estimate(names, self.eval_out, self.quick, self.eval_rate)["hours"])
        if self.phase == "evaluating":
            return now + timedelta(hours=eval_estimate(names, self.eval_out, self.quick, self.eval_rate)["hours"])
        return None

    def write_status(self):
        """Rewrite status.txt: phase, servers, runs, evaluation cells, ETA and failures."""
        now = datetime.now()
        states = self.run_states()
        counts = {k: sum(s["state"] == k for s in states.values())
                  for k in ("finished", "done", "running", "retrying", "failed", "pending", "not_started")}
        lines = [f"PokeBot overnight: status at {now.strftime('%Y-%m-%d %H:%M:%S')} (rewritten every minute)",
                 f"Phase: {self.phase}{' (QUICK)' if self.quick else ''}",
                 f"Started: {self.started.strftime('%Y-%m-%d %H:%M')}"]
        if self.plan:
            until = datetime.fromisoformat(self.plan["until"])
            eta = self.eta(states)
            lines += [f"Until: {until.strftime('%Y-%m-%d %H:%M')}",
                      f"ETA: {eta.strftime('%Y-%m-%d %H:%M') if eta else '-'}"
                      + (f" ({'on time' if eta <= until else 'past --until'})" if eta else ""),
                      f"Evaluation folder: {self.plan['eval_out']}"]
        lines.append(f"Servers: {self.servers.describe() if self.servers else 'none started'}")
        lines.append(f"Training: {counts['finished'] + counts['done']} finished ({counts['done']} tonight), "
                     f"{counts['running'] + counts['retrying']} running, {counts['failed']} failed, "
                     f"{counts['pending']} pending, {counts['not_started']} not started (deadline)")
        for name, s in states.items():
            extra = f" on {s['port']}" if s["state"] in ("running", "retrying") else ""
            lines.append(f"  {name:20s} {s['state']:12s} {s['done']:>6,}/{s['budget']:,} battles{extra}")
        if self.eval_out is not None:
            names = [n for n, s in states.items() if s["state"] in ("finished", "done")]
            e = eval_estimate(names, self.eval_out, self.quick, self.eval_rate)
            lines.append(f"Evaluation (BC + runs finished so far): {e['cells_total'] - e['cells_left']} of "
                         f"{e['cells_total']} cells done "
                         f"({e['battles_left']:,} battles left)")
        lines.append("Failures: " + ("; ".join(self.failures) if self.failures else "none"))
        lines.append(f"Log: {portable(self.overnight / 'overnight.log')}")
        path = self.overnight / "status.txt"
        tmp = path.with_name("status.txt.tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def status_loop(self):
        """Rewrite status.txt every STATUS_EVERY_S seconds until stopped."""
        while not self.status_stop.wait(STATUS_EVERY_S):
            with contextlib.suppress(Exception):
                self.write_status()

    def set_phase(self, phase: str):
        """Enter a new phase, logged and shown in status.txt."""
        self.phase = phase
        self.log(f"=== {phase} ===")
        with contextlib.suppress(Exception):
            self.write_status()

    #Phases
    def train(self):
        """ppo_seeds.py for every run left, launching none after the plan's deadline."""
        code = run_logged([sys.executable, str(SCRIPTS_DIR / "ppo_seeds.py"), *self.seeds_flags(),
                           "--parallel", str(len(self.ports)), "--base-port", str(self.ports[0]),
                           "--status-json", str(self.ppo_status), "--no-launch-after", self.plan["launch_deadline"]],
                          self.log, "  ")
        states = self.run_states()
        failed = [n for n, s in states.items() if s["state"] == "failed"]
        if failed:
            self.failures.append(f"training failed (after a retry): {', '.join(failed)}")
        elif code != 0:
            self.failures.append(f"ppo_seeds.py exited with code {code}")
        left = [n for n, s in states.items() if s["state"] == "not_started"]
        if left:
            self.log(f"Not started (no time left): {', '.join(left)}")

    def evaluate(self):
        """eval_matrix.py on every finished run, run once more if any cell failed."""
        command = [sys.executable, str(SCRIPTS_DIR / "eval_matrix.py"), "--checkpoints-dir", str(self.checkpoints),
                   "--out", str(self.eval_out), "--parallel", str(len(self.ports)), "--base-port", str(self.ports[0])]
        if self.quick:
            command += ["--quick", "--report", str(self.report), "--runs-dir", str(self.runs_dir),
                        "--pokechamp-dir", str(self.results / "pokechamp")]
        code = run_logged(command, self.log, "  ")
        if code != 0:
            self.log(f"eval_matrix.py exited with code {code}; running it once more for the missing cells")
            code = run_logged(command, self.log, "  ")
        if code != 0:
            self.failures.append(f"evaluation: eval_matrix.py exited with code {code} twice; cells are missing "
                                 f"(re-run this script to retry them)")

    #Finish
    def repo_path(self, path: Path) -> str:
        """Where *path* goes in the repo (quick and test folders map onto results/)."""
        path = path.resolve()
        for local, repo in ((self.overnight, "results/overnight"), (self.eval_out, f"results/{self.eval_out.name}"),
                            (self.runs_dir, "results/runs"), (self.report, "results/RESULTS.md")):
            if path == local:
                return repo
            if path.is_relative_to(local):
                return f"{repo}/{path.relative_to(local).as_posix()}"
        return portable(path)

    def collect(self) -> list[str]:
        """Copy finished runs' config.json and log.csv to results/runs/; returns the run names."""
        names = []
        for run_dir in sorted(p for p in self.checkpoints.iterdir() if p.is_dir()) if self.checkpoints.exists() else []:
            config = read_json(run_dir / "config.json")
            if not (config and config.get("finished") and (run_dir / "log.csv").exists()):
                continue
            dest = self.runs_dir / run_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "log.csv"):
                shutil.copy2(run_dir / name, dest / name)
            names.append(run_dir.name)
        self.log(f"results/runs: config.json and log.csv of {len(names)} finished runs"
                 + (f" ({portable(self.runs_dir)})" if self.quick else ""))
        return names

    def verify_not_ignored(self) -> list[str]:
        """Every file this job leaves under results/ that must be committed: not git-ignored, and no .pt files."""
        #Not <overnight> or the evaluation's logs/ folder: local logs, git-ignored on purpose
        roots = [self.runs_dir, self.eval_out]
        files = [p for root in roots if root.exists() for p in root.rglob("*") if p.is_file() and
                 not p.name.endswith(".tmp") and "logs" not in p.relative_to(root).parts[:-1]]
        if self.report.exists():
            files.append(self.report)
        problems = [f"{self.repo_path(p)} is a .pt file under results/" for p in files if p.suffix == ".pt"]
        paths = sorted({self.repo_path(p) for p in files})
        result = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], cwd=PROJECT_ROOT,
                                input="\n".join(paths), capture_output=True, text=True)
        if result.returncode not in (0, 1):
            problems.append(f"git check-ignore failed: {result.stderr.strip()}")
        ignored = result.stdout.split()
        problems += [f"{p} is git-ignored but should be committed" for p in ignored]
        self.log(f"git check-ignore: {len(paths)} files to commit, {len(ignored)} ignored, "
                 f"{sum(p.suffix == '.pt' for p in files)} .pt files")
        return problems

    def git_commands(self) -> list[str]:
        """The commands that commit this night's results (no .pt files: none are under results/, and no logs)."""
        #The evaluation folder's logs/ is git-ignored, so adding the folder leaves it out
        add = [p for p, local in (("results/runs", self.runs_dir), (self.repo_path(self.eval_out), self.eval_out),
                                  ("results/RESULTS.md", self.report))
               if local.exists()]
        date = self.eval_out.name
        return ["git status --short results", f"git add {' '.join(add)}",
                f'git commit -m "Overnight {date}: PPO runs, evaluation matrix ({self.repo_path(self.eval_out)}), '
                f'RESULTS.md"', "git pull --rebase", "git push"]

    def finish(self):
        """Collect results, check git-ignore, print the git commands and the failures (also after a failure)."""
        with contextlib.suppress(Exception):
            self.collect()
        try:
            self.failures += self.verify_not_ignored()
        except Exception as e:  # noqa: BLE001
            self.failures.append(f"checking git-ignore failed: {e}")
        ok = not self.failures
        write_json(self.overnight / "summary.json",
                   {"finished": datetime.now().isoformat(timespec="seconds"), "ok": ok,
                    "eval_out": self.plan["eval_out"] if self.plan else None, "failures": self.failures})
        self.log("Commit the results (from the repo root" + (", quick: shown only, nothing to commit)" if self.quick
                                                             else ")") + ":")
        for command in self.git_commands():
            self.log(f"    {command}")

    #Entry
    def run(self) -> int:
        """The whole night, from checks to results; returns the exit code."""
        args = self.args
        now = parse_now(args.now) if args.now else datetime.now()
        until = parse_clock(args.until, now)
        self.log(f"overnight.py {'--quick ' if self.quick else ''}{'--dry-run ' if args.dry_run else ''}"
                 f"started: ports {self.ports}, until {hhmm(until)}, checkpoints {portable(self.checkpoints)}")
        status_thread = threading.Thread(target=self.status_loop, daemon=True)
        status_thread.start()
        try:
            self.set_phase("checking runs")
            runs = self.check_runs()
            left = [r for r in runs if r["state"] == "left"]
            self.eval_out = self.choose_eval_out()
            calibration = {}
            if args.calibration_rate is not None:
                if left:
                    self.train_rate = args.calibration_rate
                    calibration = {"train_source": "given (--calibration-rate)",
                                   "eval_source": f"assumed {ASSUMED_EVAL_RATE:g}/s per server"}
                else:
                    self.eval_rate = args.calibration_rate
                    calibration = {"train_source": "not needed", "eval_source": "given (--calibration-rate)"}
            else:
                busy = [p for p in self.ports if port_is_up(p)]
                if busy:
                    raise SystemExit(f"port(s) {', '.join(map(str, busy))} already in use. overnight.py only uses "
                                     f"servers it starts itself: close whatever is on them (an old server or "
                                     f"overnight.py window) or pick another --base-port, then run again")
                self.set_phase("starting servers")
                self.servers = ServerManager(self.ports, self.overnight, self.log)
                self.servers.start_all()
                self.set_phase("calibrating")
                calibration = self.calibrate(runs, left)
            #Planned from the end of calibration (or the given --now)
            self.plan = self.make_plan(runs, parse_now(args.now) if args.now else datetime.now(), until, calibration)
            write_json(self.overnight / "plan.json", self.plan)
            self.print_plan(self.plan)
            if args.dry_run:
                self.set_phase("done (dry run)")
                return 0
            if left:
                self.set_phase("training")
                self.train()
            self.set_phase("evaluating")
            self.evaluate()
        except KeyboardInterrupt:
            self.failures.append("interrupted (Ctrl+C); re-run the same command to carry on")
        except SystemExit as e:
            self.failures.append(str(e))
        except Exception as e:  # noqa: BLE001
            self.failures.append(f"overnight.py crashed: {type(e).__name__}: {e}")
            self.log(traceback.format_exc())
        finally:
            if self.servers is not None:
                self.servers.stop_all()
            if not args.dry_run and self.eval_out is not None:
                self.finish()
            self.phase = ("done (dry run)" if args.dry_run else "done") + (", with failures" if self.failures else "")
            self.status_stop.set()
            with contextlib.suppress(Exception):
                self.write_status()
        if self.failures:
            self.log("FAILURES:")
            for f in self.failures:
                self.log(f"  - {f}")
            return 1
        self.log("Everything finished." + (f" Quick output in {QUICK_ROOT}" if self.quick else ""))
        return 0


#Arguments
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line flags."""
    p = argparse.ArgumentParser(description="Unattended overnight job: servers, calibration, plan, PPO, evaluation.")
    p.add_argument("--parallel", type=int, default=2, help="servers to start and runs/workers at once (default: 2)")
    p.add_argument("--base-port", type=int, default=8003,
                   help=f"port of the first server, at least {MIN_PORT} (default: 8003)")
    p.add_argument("--until", default="07:00",
                   help="HH:MM by which everything should be done; no run starts unless one run plus the "
                        "evaluation still fits (default: 07:00)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds, passed to ppo_seeds.py (default: 0 1 2)")
    p.add_argument("--all-rewards", action="store_true",
                   help="also train scratch-shaped, passed to ppo_seeds.py (default: off)")
    p.add_argument("--dry-run", action="store_true",
                   help="stop after the plan (servers and calibration still run unless --calibration-rate) "
                        "(default: off)")
    p.add_argument("--quick", action="store_true",
                   help=f"tiny version of everything in {QUICK_ROOT}, about 10 minutes (default: off)")
    p.add_argument("--calibrate-seconds", type=int,
                   help=f"seconds of calibration (default: 180, {QUICK_CALIBRATE_S} with --quick)")
    p.add_argument("--calibration-rate", type=float,
                   help="skip servers and calibration and assume this many battles/s: per run if training is left, "
                        "else for the whole evaluation; for tests with --dry-run (default: measure)")
    p.add_argument("--now", help="pretend it's this time (HH:MM or ISO) when planning; for tests (default: the clock)")
    p.add_argument("--eval-out", type=Path,
                   help="evaluation folder (default: the unfinished previous night's, else results/<today>)")
    p.add_argument("--checkpoints-dir", type=Path, help="folder of the runs (default: checkpoints/ppo)")
    p.add_argument("--overnight-dir", type=Path,
                   help="folder for overnight.log, status.txt and plan.json (default: results/overnight)")
    args = p.parse_args(argv)
    if args.base_port < MIN_PORT:
        p.error(f"--base-port must be at least {MIN_PORT} (8000: sessions, 8001: tests, 8002: PokéChamp)")
    if args.parallel < 1:
        p.error("--parallel must be at least 1")
    if args.calibration_rate is not None and not args.dry_run:
        p.error("--calibration-rate is only for --dry-run")
    if args.calibration_rate is not None and args.calibration_rate <= 0:
        p.error("--calibration-rate must be positive")
    if args.calibrate_seconds is None:
        args.calibrate_seconds = QUICK_CALIBRATE_S if args.quick else 180
    if args.quick:
        args.seeds = [0]
    return args


#Entry Point
def main():
    args = parse_args()
    if args.quick:
        shutil.rmtree(QUICK_ROOT, ignore_errors=True)
        (QUICK_ROOT / "results" / "pokechamp").mkdir(parents=True)
    with keep_awake():
        code = Overnight(args).run()
    sys.exit(code)


if __name__ == "__main__":
    main()
