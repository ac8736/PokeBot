"""
Train every PPO recipe x seed with scripts/ppo_train.py, skipping finished runs and resuming unfinished ones.

Recipes (run names <recipe>-s<seed> under --out):

    bcppo-sparse    from models/bc/bc-best/best.pt, sparse reward
    scratch-sparse  from scratch, sparse reward
    bcppo-shaped    from models/bc/bc-best/best.pt, shaped reward
    scratch-shaped  from scratch, shaped reward (only with --all-rewards)

Every run uses --budget-battles 15000, the default opponent pool, --value-scale
1.5 and --device cpu. The queue is seed-major (every recipe's seed 0, then seed
1, ...). --parallel N plays N runs at once, one per Showdown server on
--base-port .. --base-port+N-1; this script never starts servers.

Before anything launches, every run that already has a config.json (or a
last.pt) is checked against its recipe: budget, reward, shaping, opponents,
init, lr, KL settings, critic warm-up, value scale, seed and device must match,
or the script stops and says what differs. --threads, --port and --out may
differ. A failed run is relaunched with --resume up to --retries times. With
--no-launch-after, no run (or retry) starts after that time.

From the repo root, with servers on 8003 and 8004:
    .venv\\Scripts\\python.exe scripts/ppo_seeds.py --parallel 2 --base-port 8003
    .venv\\Scripts\\python.exe scripts/ppo_seeds.py --check-only
"""

import argparse
import importlib.util
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PPO_TRAIN = PROJECT_ROOT / "scripts" / "ppo_train.py"
BC_CHECKPOINT = PROJECT_ROOT / "models" / "bc" / "bc-best" / "best.pt"
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "ppo"

#Constants
RECIPES = {
    "bcppo-sparse": ["--init", str(BC_CHECKPOINT), "--reward", "sparse"],
    "scratch-sparse": ["--reward", "sparse"],
    "bcppo-shaped": ["--init", str(BC_CHECKPOINT), "--reward", "shaped"],
}
EXTRA_RECIPES = {"scratch-shaped": ["--reward", "shaped"]}  #--all-rewards
VALUE_SCALE = "1.5"
DEVICE = "cpu"
FORBIDDEN_PORTS = (8001, 8002)  #8001: tests' second server, 8002: PokéChamp
#Settings that define a recipe; anything else (threads, port, out, resume, ...) may differ
MATCH_KEYS = ("init", "reward", "shaping_hp", "shaping_alive", "opponents", "budget_battles", "battles_per_iter",
              "seed", "value_scale", "gamma", "gae_lambda", "lr", "kl_coef", "kl_coef_final", "critic_warmup_iters",
              "critic_warmup_lr", "device")
SERVER_POLL_S = 5


#Helpers
def load_ppo_train() -> ModuleType:
    """scripts/ppo_train.py as a module, for its parse_args() and portable()."""
    spec = importlib.util.spec_from_file_location("ppo_train", PPO_TRAIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def server_is_up(port: int) -> bool:
    """True if something accepts connections on localhost:*port*."""
    try:
        with socket.create_connection(("localhost", port), timeout=3):
            return True
    except OSError:
        return False


def stamp() -> str:
    """The time of day, for prefixing output lines."""
    return datetime.now().strftime("%H:%M:%S")


def train_args(recipe: str, seed: int, args: argparse.Namespace) -> list[str]:
    """ppo_train.py flags of one run, without --port (and without --resume)."""
    flags = {**RECIPES, **EXTRA_RECIPES}[recipe]
    return ["--run", f"{recipe}-s{seed}", *flags, "--seed", str(seed),
            "--budget-battles", str(args.budget_battles), "--battles-per-iter", str(args.battles_per_iter),
            "--value-scale", VALUE_SCALE, "--device", DEVICE, "--threads", str(args.threads), "--out", str(args.out)]


def saved_config(run_dir: Path) -> dict | None:
    """The run's config.json, else the config inside its last.pt, else None (a run that hasn't started)."""
    config = run_dir / "config.json"
    if config.exists():
        return json.loads(config.read_text(encoding="utf-8"))
    last = run_dir / "last.pt"
    if last.exists():
        import torch
        return torch.load(last, map_location="cpu", weights_only=False).get("config")
    return None


def battles_done(run_dir: Path) -> int:
    """Battles in the run's log.csv (0 if it has none)."""
    log = run_dir / "log.csv"
    if not log.exists():
        return 0
    import csv
    with log.open(newline="", encoding="utf-8") as f:
        return sum(int(float(r["battles"])) for r in csv.DictReader(f) if r.get("battles"))


#Planning
def plan_runs(args: argparse.Namespace) -> tuple[list[dict], list[str]]:
    """
    Every run in seed-major order with its state, and the config mismatches found.

    Returns
    -------
    runs : list[dict]
        "name", "recipe", "seed", "argv" (ppo_train.py flags), "state" ("finished", "resume" or "new"),
        "battles_done", "budget".
    problems : list[str]
        One line per run whose saved config doesn't match its recipe.
    """
    ppo_train = load_ppo_train()
    recipes = args.recipes or list(RECIPES) + (list(EXTRA_RECIPES) if args.all_rewards else [])
    runs, problems = [], []
    for seed in args.seeds:
        for recipe in recipes:
            argv = train_args(recipe, seed, args)
            name = f"{recipe}-s{seed}"
            run_dir = args.out / name
            expected = {k: ppo_train.portable(v) for k, v in vars(ppo_train.parse_args(argv)).items()}
            config = saved_config(run_dir)
            state = "new"
            if config is not None:
                diff = [f"{k} {config.get(k)!r} (recipe wants {expected.get(k)!r})" for k in MATCH_KEYS
                        if config.get(k) != expected.get(k)]
                if diff:
                    problems.append(f"{name}: {run_dir / 'config.json'} has {'; '.join(diff)}")
                state = "finished" if config.get("finished") else "resume"
            runs.append({"name": name, "recipe": recipe, "seed": seed, "argv": argv, "state": state,
                         "battles_done": battles_done(run_dir), "budget": args.budget_battles})
    return runs, problems


#Running
class Status:
    """Per-run state, written to --status-json on every change (overnight.py reads it)."""

    def __init__(self, runs: list[dict], path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.runs = {r["name"]: {"recipe": r["recipe"], "seed": r["seed"], "budget": r["budget"],
                                 "battles_done": r["battles_done"], "port": None, "attempts": 0,
                                 "state": "skipped" if r["state"] == "finished" else "pending",
                                 "started": None, "ended": None} for r in runs}
        self.write()

    def update(self, name: str, **fields: Any):
        """Change one run's state fields and rewrite the status file."""
        with self.lock:
            self.runs[name].update(fields)
            self.write()

    def write(self):
        """Write every run's state to the status file atomically (nothing without --status-json)."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps({"updated": datetime.now().isoformat(timespec="seconds"), "runs": self.runs},
                                  indent=1), encoding="utf-8")
        tmp.replace(self.path)


def wait_for_server(port: int, minutes: float) -> bool:
    """Wait up to *minutes* for a server on *port* (overnight.py may be restarting it)."""
    end = time.monotonic() + minutes * 60
    while not server_is_up(port):
        if time.monotonic() > end:
            return False
        time.sleep(SERVER_POLL_S)
    return True


def run_once(run: dict, port: int, args: argparse.Namespace) -> int:
    """One ppo_train.py attempt on *port*, its output prefixed and copied to <out>/<run>/console.log."""
    command = [sys.executable, str(PPO_TRAIN), *run["argv"], "--port", str(port), "--resume"]
    print(f"{stamp()} [{port} {run['name']}] $ {' '.join(command[1:])}", flush=True)
    log_path = args.out / run["name"] / "console.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"--- {datetime.now().isoformat(timespec='seconds')}: port {port} ---\n")
        proc = subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            log.write(line)
            log.flush()
            if " - WARNING - " not in line and " - INFO - " not in line:
                print(f"{stamp()} [{port} {run['name']}] {line.rstrip()}", flush=True)
        return proc.wait()


def worker(port: int, jobs: queue.Queue, status: Status, args: argparse.Namespace, deadline: datetime | None):
    """Take runs from *jobs* until it's empty, each on *port*, retrying failures with --resume."""
    while True:
        try:
            run = jobs.get_nowait()
        except queue.Empty:
            return
        for attempt in range(1, args.retries + 2):
            if deadline is not None and datetime.now() > deadline:
                print(f"{stamp()} [{port} {run['name']}] not started: past --no-launch-after "
                      f"{deadline.isoformat(timespec='minutes')}", flush=True)
                status.update(run["name"], state="not_started")
                break
            if not wait_for_server(port, args.server_wait):
                print(f"{stamp()} [{port} {run['name']}] no Showdown server on localhost:{port} after "
                      f"{args.server_wait:g} min", flush=True)
                code = -1
            else:
                status.update(run["name"], state="running" if attempt == 1 else "retrying", port=port,
                              attempts=attempt, started=datetime.now().isoformat(timespec="seconds"))
                code = run_once(run, port, args)
            if code == 0:
                status.update(run["name"], state="done", ended=datetime.now().isoformat(timespec="seconds"),
                              battles_done=battles_done(args.out / run["name"]))
                break
            print(f"{stamp()} [{port} {run['name']}] exited with code {code} (attempt {attempt} of "
                  f"{args.retries + 1})", flush=True)
            status.update(run["name"], state="failed", ended=datetime.now().isoformat(timespec="seconds"),
                          battles_done=battles_done(args.out / run["name"]))


#Arguments
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command-line flags."""
    p = argparse.ArgumentParser(description="Train every PPO recipe x seed, skipping finished runs.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds to train (default: 0 1 2)")
    p.add_argument("--all-rewards", action="store_true",
                   help="also train scratch-shaped (from scratch, shaped reward) (default: off)")
    p.add_argument("--recipes", nargs="+", choices=[*RECIPES, *EXTRA_RECIPES],
                   help="only these recipes, e.g. for smoke tests (default: the three main ones)")
    p.add_argument("--budget-battles", type=int, default=15000,
                   help="battles per run; only smoke tests change it (default: 15000)")
    p.add_argument("--battles-per-iter", type=int, default=256,
                   help="battles per iteration; only smoke tests change it (default: 256)")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads per run (default: 4)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="parent folder of run folders (default: checkpoints/ppo)")
    p.add_argument("--parallel", type=int, default=1, help="runs at once, one per server (default: 1)")
    p.add_argument("--base-port", type=int, default=8003,
                   help="port of the first server; run k uses --base-port+k (default: 8003)")
    p.add_argument("--retries", type=int, default=1, help="relaunches of a failed run with --resume (default: 1)")
    p.add_argument("--server-wait", type=float, default=10,
                   help="minutes to wait for a run's server before the attempt fails (default: 10)")
    p.add_argument("--no-launch-after", type=datetime.fromisoformat,
                   help="ISO date-time after which no run or retry starts (default: none)")
    p.add_argument("--status-json", type=Path, help="file to keep each run's state in (default: none)")
    p.add_argument("--check-only", action="store_true",
                   help="check the saved configs, print the plan and exit without training (default: off)")
    args = p.parse_args(argv)
    args.out = args.out.resolve()
    if args.parallel < 1:
        p.error("--parallel must be at least 1")
    ports = [args.base_port + k for k in range(args.parallel)]
    if any(port in FORBIDDEN_PORTS for port in ports):
        p.error("ports 8001 (tests) and 8002 (PokéChamp) are reserved; use --base-port 8003 or higher")
    return args


#Entry Point
def main():
    args = parse_args()
    runs, problems = plan_runs(args)
    if problems:
        print("Saved runs don't match their recipes, so they can't be skipped or resumed:", file=sys.stderr)
        for line in problems:
            print(f"  {line}", file=sys.stderr)
        print("Move those folders aside (or fix the flags) and run again.", file=sys.stderr)
        sys.exit(1)

    status = Status(runs, args.status_json)
    for r in runs:
        what = {"finished": "finished, skip", "resume": f"resume ({r['battles_done']:,} battles done)",
                "new": "new"}[r["state"]]
        print(f"{r['name']:20s} {what}")
    todo = [r for r in runs if r["state"] != "finished"]
    print(f"{len(todo)} of {len(runs)} runs to train, {args.parallel} at a time on ports "
          f"{args.base_port}..{args.base_port + args.parallel - 1}", flush=True)
    if args.check_only or not todo:
        return

    jobs: queue.Queue = queue.Queue()
    for r in todo:
        jobs.put(r)
    threads = [threading.Thread(target=worker, args=(args.base_port + k, jobs, status, args, args.no_launch_after),
                                daemon=True) for k in range(min(args.parallel, len(todo)))]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(1)

    failed = [n for n, s in status.runs.items() if s["state"] == "failed"]
    left = [n for n, s in status.runs.items() if s["state"] == "not_started"]
    done = [n for n, s in status.runs.items() if s["state"] == "done"]
    print(f"\nTrained {len(done)} runs" + (f": {', '.join(done)}" if done else ""))
    if left:
        print(f"Not started (past --no-launch-after): {', '.join(left)}")
    if failed:
        print(f"FAILED: {', '.join(failed)}. Run the same command again to resume them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
