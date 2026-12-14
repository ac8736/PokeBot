"""
PPO fine-tuning of PolicyValueNet against a pool of opponents on a local Showdown server.

From BC (--init models/bc/bc-best/best.pt) or from scratch (no --init). Every
iteration plays --battles-per-iter battles (split across --opponents by weight)
with a CPU copy of the network, then runs one PPO update; the two strictly
alternate. A run stops after --budget-battles battles, the same for every run
of the experiment. With --init, the first --critic-warmup-iters iterations
train only the value head (policy frozen) at --critic-warmup-lr, then every
parameter trains at --lr. Warm-up battles count toward --budget-battles: a
15000-battle run from BC spends 5 x 256 = 1280 of them on the critic.

--reward sparse gives +1 / -1 / 0 at the end of a battle; --reward shaped adds
potential-based shaping on HP and Pokemon left (pokebot/ppo/reward.py), and
the critic learns the shaped return. Keep --value-scale at 1.5 for both.

Run names are <recipe>-s<seed>: bcppo-sparse-s0..2 and bcppo-shaped-s0..2
(from BC) and scratch-sparse-s0..2 (from scratch).

Showdown's battle RNG can't be seeded from here, so runs aren't bit-for-bit
reproducible even with the same --seed (python, numpy and torch are seeded);
that's why every recipe runs with 3 seeds.

Output in <out>/<run>/: config.json, log.csv, last.pt (resume point),
iter_XXXX.pt every --save-every iterations, and best.pt, the FINAL weights
(no selection; the name only makes bc_play.py label it by run name). A finished
run under checkpoints/ppo also gets config.json and log.csv copied to
results/runs/<run>/ for git.

Start a server first (.\\scripts\\start_server.ps1 [port]), then from the repo root:
    .venv\\Scripts\\python.exe scripts/ppo_train.py --run bcppo-sparse-s0 --init models/bc/bc-best/best.pt --seed 0 --port 8003
    .venv\\Scripts\\python.exe scripts/ppo_train.py --run bcppo-shaped-s0 --init models/bc/bc-best/best.pt --reward shaped --seed 0 --port 8003
    .venv\\Scripts\\python.exe scripts/ppo_train.py --run scratch-sparse-s0 --seed 0 --port 8003
    .venv\\Scripts\\python.exe scripts/ppo_train.py --run bcppo-sparse-s0 --init models/bc/bc-best/best.pt --seed 0 --port 8003 --resume
"""

import argparse
import asyncio
import contextlib
import csv
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from poke_env import LocalhostServerConfiguration, ServerConfiguration

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BC_CHECKPOINT = PROJECT_ROOT / "models" / "bc" / "bc-best" / "best.pt"
DEFAULT_OUT = PROJECT_ROOT / "checkpoints" / "ppo"
RESULTS_RUNS = PROJECT_ROOT / "results" / "runs"

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.accounts import unique_account  # noqa: E402
from pokebot.model import PolicyValueNet, load_checkpoint, save_checkpoint  # noqa: E402
from pokebot.ppo.buffer import Buffer, compute_gae, policy_log_probs  # noqa: E402
from pokebot.ppo.losses import PPOConfig, ppo_update  # noqa: E402
from pokebot.ppo.opponents import (  # noqa: E402
    DEFAULT_OPPONENTS, RandomTeamBuilder, make_opponent, parse_opponents, split_battles,
)
from pokebot.ppo.reward import DEFAULT_ALIVE_COEF, DEFAULT_HP_COEF, MAX_ABS_PHI, REWARDS, make_reward  # noqa: E402
from pokebot.ppo.rollout import RolloutPlayer, abandon_unfinished, reset_all, run_rollout  # noqa: E402

#Constants
FORMAT = "gen9ou"
TEAM_SET = "train"
INTERRUPT_ENV = "POKEBOT_PPO_INTERRUPT"  #test hook: iteration (0-based) to interrupt after its first finished battle
#Flags that must match when resuming, or the run would silently change recipe
RESUME_KEYS = ("init", "reward", "shaping_hp", "shaping_alive", "opponents", "budget_battles", "battles_per_iter",
               "seed", "value_scale", "gamma", "gae_lambda", "kl_coef", "kl_coef_final", "critic_warmup_iters",
               "critic_warmup_lr", "lr")

#Windows SetThreadExecutionState flags
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


#Arguments
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the flags and fill in the defaults that depend on --init."""
    p = argparse.ArgumentParser(description="PPO fine-tuning of PokeBot against an opponent pool.")
    p.add_argument("--run", required=True, help="run name, <recipe>-s<seed>, e.g. bcppo-sparse-s0; output goes to <out>/<run> (required)")
    p.add_argument("--init", type=Path,
                   help="start from these weights, e.g. models/bc/bc-best/best.pt (default: none, from scratch)")
    p.add_argument("--reward", choices=list(REWARDS), default="sparse", help="reward function (default: sparse)")
    p.add_argument("--shaping-hp", type=float, default=DEFAULT_HP_COEF,
                   help=f"--reward shaped: weight of the mean-HP-fraction difference in Phi "
                        f"(default: {DEFAULT_HP_COEF})")
    p.add_argument("--shaping-alive", type=float, default=DEFAULT_ALIVE_COEF,
                   help=f"--reward shaped: weight of the alive-count difference / 6 in Phi; the two weights "
                        f"must sum to at most {MAX_ABS_PHI} (default: {DEFAULT_ALIVE_COEF})")
    p.add_argument("--opponents", default=DEFAULT_OPPONENTS,
                   help=f"opponent pool as name:weight,... from heuristic, maxpower, random, bc "
                        f"(default: {DEFAULT_OPPONENTS})")
    #PPO
    p.add_argument("--gamma", type=float, default=0.99, help="discount (default: 0.99)")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda (default: 0.95)")
    p.add_argument("--clip", type=float, default=0.2, help="PPO ratio clip (default: 0.2)")
    p.add_argument("--ppo-epochs", type=int, default=4, help="epochs over each rollout (default: 4)")
    p.add_argument("--minibatch", type=int, default=1024, help="decisions per minibatch (default: 1024)")
    p.add_argument("--vf-coef", type=float, default=0.5, help="value loss coefficient (default: 0.5)")
    p.add_argument("--ent-coef", type=float, default=0.01, help="entropy bonus coefficient (default: 0.01)")
    p.add_argument("--grad-clip", type=float, default=0.5, help="gradient norm clip (default: 0.5)")
    p.add_argument("--lr", type=float, help="AdamW learning rate (default: 1e-5 with --init, 3e-4 without)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (default: 0.0)")
    p.add_argument("--kl-coef", type=float,
                   help="KL penalty toward the frozen BC policy at the start (default: 0.1 with --init; "
                        "always 0 without --init)")
    p.add_argument("--kl-coef-final", type=float, default=0.02,
                   help="KL coefficient at the end of the budget, decayed linearly (default: 0.02; 0 without --init)")
    p.add_argument("--critic-warmup-iters", type=int, default=5,
                   help="first iterations that train only the value head, with --init; their battles count toward "
                        "--budget-battles (default: 5; 0 without --init)")
    #3e-4 left the warm-up value loss less than halfway to the value head's floor after 5
    #iterations; 3e-3 reaches it in 2 without overfitting held-out rollouts
    p.add_argument("--critic-warmup-lr", type=float, default=3e-3,
                   help="learning rate of the value head during the critic warm-up iterations; --lr after them "
                        "(default: 3e-3)")
    p.add_argument("--value-scale", type=float, default=1.5,
                   help="value targets are divided by this and critic outputs multiplied by it; keep it equal "
                        "across runs (default: 1.5)")
    #Budget and rollouts
    p.add_argument("--budget-battles", type=int, default=15000, help="battles in the whole run (default: 15000)")
    p.add_argument("--battles-per-iter", type=int, default=256, help="battles per iteration (default: 256)")
    p.add_argument("--concurrency", type=int, default=16, help="battles played at once (default: 16)")
    p.add_argument("--iter-timeout", type=float, default=15.0,
                   help="minutes before an iteration's unfinished battles are forfeited and dropped (default: 15)")
    p.add_argument("--save-every", type=int, default=10, help="iterations between iter_XXXX.pt files (default: 10)")
    #Machine
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                   help="where the PPO update runs; rollouts always use a CPU copy (default: cpu)")
    p.add_argument("--threads", type=int, default=4, help="torch CPU threads, leaving cores for Showdown (default: 4)")
    p.add_argument("--port", type=int, default=8000, help="Showdown server port on localhost (default: 8000)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="parent folder of run folders (default: checkpoints/ppo)")
    p.add_argument("--seed", type=int, default=0, help="python/numpy/torch seed (default: 0)")
    p.add_argument("--resume", action="store_true", help="continue this run from its last.pt (default: off)")
    args = p.parse_args(argv)

    if args.init is not None:
        if not args.init.exists():
            p.error(f"--init: {args.init} does not exist")
        args.lr = 1e-5 if args.lr is None else args.lr
        args.kl_coef = 0.1 if args.kl_coef is None else args.kl_coef
    else:
        args.lr = 3e-4 if args.lr is None else args.lr
        if args.kl_coef:
            print("Note: --kl-coef is forced to 0 without --init.")
        args.kl_coef, args.kl_coef_final, args.critic_warmup_iters = 0.0, 0.0, 0
    try:
        args.opponent_pool = parse_opponents(args.opponents)
    except ValueError as e:
        p.error(f"--opponents: {e}")
    if args.shaping_hp < 0 or args.shaping_alive < 0 or args.shaping_hp + args.shaping_alive > MAX_ABS_PHI:
        p.error(f"--shaping-hp and --shaping-alive must be >= 0 and sum to at most {MAX_ABS_PHI}, "
                f"so |Phi| <= {MAX_ABS_PHI} and shaped returns fit --value-scale 1.5")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("--device cuda was given, but torch can't see a GPU")
    for name in ("budget_battles", "battles_per_iter", "concurrency", "ppo_epochs", "minibatch", "save_every",
                 "threads"):
        if getattr(args, name) < 1:
            p.error(f"--{name.replace('_', '-')} must be at least 1")
    return args


#Helpers
def portable(value: Any) -> Any:
    """Paths inside the project are stored relative to it, so files carry no local paths."""
    if isinstance(value, Path):
        try:
            return value.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(value)
    return value


def git_commit() -> str:
    """Hash of HEAD, or "unknown" outside a git checkout."""
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def detect_hardware() -> dict:
    """CPU, core count, RAM (if psutil is installed) and GPU of this machine."""
    info = {"cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count(),
            "platform": platform.platform(), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    with contextlib.suppress(ImportError):
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    return info


def server_configuration(port: int) -> ServerConfiguration:
    """poke-env configuration for a Showdown server on localhost:*port*."""
    return ServerConfiguration(f"ws://localhost:{port}/showdown/websocket",
                               LocalhostServerConfiguration.authentication_url)


def server_is_up(port: int) -> bool:
    """True if something accepts connections on localhost:*port*."""
    try:
        with socket.create_connection(("localhost", port), timeout=3):
            return True
    except OSError:
        return False


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Keep Windows from sleeping while the run goes (restored on exit); a no-op elsewhere."""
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


def kl_coef_at(battles_done: int, args: argparse.Namespace) -> float:
    """KL coefficient, decayed linearly from --kl-coef to --kl-coef-final over the budget."""
    frac = min(1.0, battles_done / args.budget_battles)
    return args.kl_coef + (args.kl_coef_final - args.kl_coef) * frac


def explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    """1 - Var(target - pred) / Var(target); nan when the target is constant."""
    var = np.var(target)
    return float("nan") if var == 0 else float(1 - np.var(target - pred) / var)


def set_seed(seed: int):
    """Seed python, numpy and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


#Run State
def rng_states(np_rng: np.random.Generator, builders: dict[str, RandomTeamBuilder]) -> dict:
    """Every RNG state the run depends on."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "np_rng": np_rng.bit_generator.state,
        "teams": {k: b.rng.getstate() for k, b in builders.items()},
    }


def restore_rng_states(states: dict, np_rng: np.random.Generator, builders: dict[str, RandomTeamBuilder]):
    """Undo rng_states()."""
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])
    np_rng.bit_generator.state = states["np_rng"]
    for k, b in builders.items():
        b.rng.setstate(states["teams"][k])


def save_run_state(path: Path, net: PolicyValueNet, optimizer: torch.optim.Optimizer, progress: dict,
                   rngs: dict, config: dict, finished: bool):
    """Write a resumable checkpoint with save_checkpoint, atomically (temp file, then rename)."""
    tmp = path.with_suffix(".tmp")
    save_checkpoint(tmp, net, optimizer=optimizer.state_dict(), rng=rngs, config=config,
                    finished=finished, **progress)
    os.replace(tmp, path)


def load_run_state(path: Path, net: PolicyValueNet, optimizer: torch.optim.Optimizer,
                   np_rng: np.random.Generator, builders: dict[str, RandomTeamBuilder]) -> dict:
    """Restore weights, optimizer and RNGs from *path*; return the progress counters."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    net.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng_states(state["rng"], np_rng, builders)
    return {k: state[k] for k in ("iteration", "battles_done", "seconds", "kl_coef")}


def log_fields(opponents: list[str]) -> list[str]:
    """log.csv columns."""
    return ["iteration", "battles", "decisions", "win_rate", *(f"win_{n}" for n in opponents),
            "policy_loss", "value_loss", "entropy", "approx_kl", "kl_to_bc", "clip_frac", "explained_var",
            "kl_coef", "lr", "critic_only", "dropped", "timed_out", "fallback_steps", "repeat_requests",
            "ratio_dev_first", "kl_to_bc_first",
            "seconds", "battles_per_s", "decisions_per_s", "hours"]


def trim_log(path: Path, next_iteration: int):
    """Drop log rows at or past *next_iteration* (written before an interrupted save)."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    kept = [rows[0]] + [r for r in rows[1:] if int(r[0]) < next_iteration]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(kept)


def read_finished(run_dir: Path) -> bool:
    """True if config.json or last.pt says the run finished."""
    config = run_dir / "config.json"
    if config.exists() and json.loads(config.read_text()).get("finished"):
        return True
    last = run_dir / "last.pt"
    if last.exists():
        return bool(torch.load(last, map_location="cpu", weights_only=False).get("finished"))
    return False


#Training
def train(args: argparse.Namespace) -> int:
    """Run (or resume) one PPO run. Returns the exit code."""
    run_dir = args.out / args.run
    if read_finished(run_dir):
        print(f"{args.run} already finished ({run_dir}); nothing to do.")
        return 0
    last_path = run_dir / "last.pt"
    if last_path.exists() and not args.resume:
        print(f"{run_dir} already has a run. Pass --resume to continue it, or pick another --run.", file=sys.stderr)
        return 1
    if not server_is_up(args.port):
        print(f"No Showdown server on localhost:{args.port}. Start one: .\\scripts\\start_server.ps1 {args.port}",
              file=sys.stderr)
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    device = torch.device(args.device)
    names = [n for n, _ in args.opponent_pool]
    weights = [w for _, w in args.opponent_pool]

    #Networks: the one being trained, its CPU copy for rollouts, and the frozen BC reference
    net = PolicyValueNet().to(device)
    if args.init is not None:
        init_net, _ = load_checkpoint(args.init, device)
        net.load_state_dict(init_net.state_dict())
        del init_net
    ref_path = args.init if args.init is not None else BC_CHECKPOINT
    ref_net, _ = load_checkpoint(ref_path, device)  #KL target with --init; a drift measure without
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    np_rng = np.random.default_rng(args.seed)
    builders = {"ours": RandomTeamBuilder.from_set(TEAM_SET, args.seed * 1000 + 1),
                "theirs": RandomTeamBuilder.from_set(TEAM_SET, args.seed * 1000 + 2)}

    config = {k: portable(v) for k, v in vars(args).items() if k != "opponent_pool"}
    config.update(opponent_weights=dict(args.opponent_pool), git_commit=git_commit(), hardware=detect_hardware(),
                  team_set=TEAM_SET, format=FORMAT, finished=False)

    n_iters = math.ceil(args.budget_battles / args.battles_per_iter)
    progress = {"iteration": 0, "battles_done": 0, "seconds": 0.0, "kl_coef": kl_coef_at(0, args)}
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        changed = [k for k in RESUME_KEYS if state["config"].get(k) != config.get(k)]
        if changed:
            print(f"--resume with different settings than the run started with: "
                  f"{', '.join(f'{k} {state['config'].get(k)!r} -> {config.get(k)!r}' for k in changed)}",
                  file=sys.stderr)
            return 1
        del state
        progress = load_run_state(last_path, net, optimizer, np_rng, builders)
        trim_log(run_dir / "log.csv", progress["iteration"])
        #Numbered like the "it N/M" lines: the next iteration to play
        print(f"Resuming {args.run} at iteration {progress['iteration'] + 1}/{n_iters} "
              f"({progress['battles_done']:,} battles done)")
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    rollout_net = PolicyValueNet()
    rollout_net.load_state_dict(net.state_dict())
    rollout_net.eval()
    bc_opponent_net = None
    if "bc" in names:
        bc_opponent_net, _ = load_checkpoint(BC_CHECKPOINT, "cpu")

    #Players, created once per run: one learner per opponent, all sharing the rollout net
    common = dict(battle_format=FORMAT, server_configuration=server_configuration(args.port))
    reward_kwargs = {"hp_coef": args.shaping_hp, "alive_coef": args.shaping_alive} if args.reward == "shaped" else {}
    reward_fn = make_reward(args.reward, **reward_kwargs)
    pairs = []
    for name, w in args.opponent_pool:
        slots = max(1, round(args.concurrency * w))
        learner = RolloutPlayer(account_configuration=unique_account("PPO"), net=rollout_net,
                                max_concurrent_battles=slots, team=builders["ours"], reward_fn=reward_fn,
                                gamma=args.gamma, opponent_name=name, **common)
        opponent = make_opponent(name, bc_opponent_net, account_configuration=unique_account(name.capitalize()),
                                 max_concurrent_battles=slots, team=builders["theirs"], **common)
        pairs.append((learner, opponent))
    players = [p for pair in pairs for p in pair]

    fields = log_fields(names)
    log_path = run_dir / "log.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    print(f"Run {args.run}: {'from ' + portable(args.init) if args.init else 'from scratch'}, "
          f"reward {args.reward}, opponents {args.opponents}")
    print(f"Update on {device}, rollouts on cpu, {args.threads} threads, server localhost:{args.port}, "
          f"{n_iters} iterations of {args.battles_per_iter} battles (budget {args.budget_battles:,})", flush=True)

    hook = os.environ.get(INTERRUPT_ENV)
    hook_iter = int(hook) if hook else None
    saved_rngs = rng_states(np_rng, builders)
    if not last_path.exists():
        save_run_state(last_path, net, optimizer, progress, saved_rngs, config, finished=False)
    session_start, session_battles = time.perf_counter(), 0
    phase = "rollout"
    try:
        for it in range(progress["iteration"], n_iters):
            iter_start = time.perf_counter()
            n = min(args.battles_per_iter, args.budget_battles - progress["battles_done"])
            counts = split_battles(n, weights)
            learners = [l for l, _ in pairs]
            stop_check = None
            if hook_iter == it:
                stop_check = lambda: sum(len(l.trajectories) for l in learners) >= 1  # noqa: E731

            #Rollout
            phase = "rollout"
            timed_out = asyncio.run(run_rollout([(l, o, c) for (l, o), c in zip(pairs, counts)],
                                                args.iter_timeout * 60, stop_check))
            trajectories, per_opp = [], {}
            for learner in learners:
                trajs, c = learner.drain()
                trajectories += trajs
                per_opp[learner.opponent_name] = c
            reset_all(players)
            #Everything asked for but not trained on: no steps, forfeited, or never started before a timeout
            dropped = n - len(trajectories)
            if not trajectories:
                raise RuntimeError(f"iteration {it} finished no battles ({dropped} dropped); is the server healthy?")

            #Update. buf.reward holds the chosen reward (shaped or sparse), so GAE's
            #returns, the critic's targets, are returns of that same reward
            phase = "update"
            buf = Buffer.from_trajectories(trajectories)
            buf.adv, buf.ret = compute_gae(buf.reward, buf.value, buf.done, args.gamma, args.gae_lambda,
                                           args.value_scale)
            buf.bc_logp = policy_log_probs(ref_net, buf)
            kl_coef = kl_coef_at(progress["battles_done"], args)
            critic_only = args.init is not None and it < args.critic_warmup_iters
            lr = args.critic_warmup_lr if critic_only else args.lr
            for group in optimizer.param_groups:
                group["lr"] = lr
            cfg = PPOConfig(clip=args.clip, vf_coef=args.vf_coef, ent_coef=args.ent_coef, kl_coef=kl_coef,
                            value_scale=args.value_scale, ppo_epochs=args.ppo_epochs, minibatch=args.minibatch,
                            grad_clip=args.grad_clip)
            stats = ppo_update(net, optimizer, buf, cfg, np_rng, critic_only=critic_only, debug_dir=run_dir)
            rollout_net.load_state_dict(net.state_dict())

            #Bookkeeping
            seconds = time.perf_counter() - iter_start
            progress["iteration"] = it + 1
            progress["battles_done"] += n
            progress["seconds"] += seconds
            progress["kl_coef"] = kl_coef
            session_battles += n
            wins = {}
            for name, c in per_opp.items():
                played = c["won"] + c["lost"] + c["tied"]
                wins[name] = c["won"] / played if played else float("nan")
            kept = len(trajectories)
            row = {
                "iteration": it, "battles": n, "decisions": len(buf),
                "win_rate": sum(c["won"] for c in per_opp.values()) / kept,
                **{f"win_{k}": v for k, v in wins.items()},
                **{k: stats[k] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "kl_to_bc",
                                         "clip_frac", "ratio_dev_first", "kl_to_bc_first")},
                "explained_var": explained_variance(buf.value * args.value_scale, buf.ret),
                "kl_coef": kl_coef, "lr": lr, "critic_only": int(critic_only), "dropped": dropped,
                "timed_out": int(timed_out),
                "fallback_steps": sum(c["fallback_steps"] for c in per_opp.values()),
                "repeat_requests": sum(c["repeat_requests"] for c in per_opp.values()), "seconds": seconds, "battles_per_s": n / seconds,
                "decisions_per_s": len(buf) / seconds, "hours": progress["seconds"] / 3600,
            }
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])

            saved_rngs = rng_states(np_rng, builders)
            save_run_state(last_path, net, optimizer, progress, saved_rngs, config, finished=False)
            if (it + 1) % args.save_every == 0:
                save_checkpoint(run_dir / f"iter_{it + 1:04d}.pt", net, iteration=it + 1,
                                battles_done=progress["battles_done"], config=config)
            phase = "rollout"

            rate = session_battles / (time.perf_counter() - session_start)
            eta_h = (args.budget_battles - progress["battles_done"]) / rate / 3600
            win_text = " ".join(f"{k} {v:.0%}" for k, v in wins.items())
            print(f"it {it + 1}/{n_iters} | {n} battles {len(buf)} dec | win {win_text} | "
                  f"pi {stats['policy_loss']:+.4f} v {stats['value_loss']:.4f} ent {stats['entropy']:.3f} "
                  f"kl_bc {stats['kl_to_bc']:.4f} ev {row['explained_var']:.2f}{' (critic only)' if critic_only else ''} | "
                  f"drop {dropped}"
                  f"{' TIMEOUT' if timed_out else ''} | {n / seconds:.2f} b/s | ETA {eta_h:.1f}h", flush=True)
    except BaseException as e:
        #last.pt first: only if the weights still match the last finished iteration
        if phase != "update":
            save_run_state(last_path, net, optimizer, progress, saved_rngs, config, finished=False)
            print(f"\n{type(e).__name__}: wrote {last_path} (iteration {progress['iteration']}). "
                  f"Resume with the same command plus --resume.", file=sys.stderr, flush=True)
        else:
            print(f"\n{type(e).__name__} during the update; {last_path} still holds iteration "
                  f"{progress['iteration']}. Resume with the same command plus --resume.", file=sys.stderr, flush=True)
        with contextlib.suppress(BaseException):
            asyncio.run(abandon_unfinished(pairs, grace_s=10.0))
        raise

    #Finished: best.pt is simply the final weights
    save_checkpoint(run_dir / "best.pt", net, iteration=progress["iteration"],
                    battles_done=progress["battles_done"], config=config)
    save_run_state(last_path, net, optimizer, progress, saved_rngs, config, finished=True)
    config["finished"] = True
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    if args.out.resolve() == DEFAULT_OUT.resolve():
        dest = RESULTS_RUNS / args.run
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "log.csv"):
            shutil.copy2(run_dir / name, dest / name)
        print(f"Copied config.json and log.csv to {portable(dest)}")
    print(f"Finished {args.run}: {progress['battles_done']:,} battles in {progress['seconds'] / 3600:.2f} h. "
          f"Final weights: {portable(run_dir / 'best.pt')}")
    return 0


#Entry Point
def main():
    args = parse_args()
    with keep_awake():
        code = train(args)
    sys.exit(code)


if __name__ == "__main__":
    main()
