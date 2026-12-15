"""
The report's figures: PNGs in results/figures/, drawn only from committed results.

Reads results/runs/<run>/log.csv (training curves), the evaluation folder's
cells/, elo.json and cost/ (eval_matrix.py's output), and results/pokechamp/
(PokéChamp's JSONL). It plays nothing and needs no server, so the figures can be
redrawn on any clone. Eight figures:

    training_heuristic.png   win rate vs the heuristic bot during training, per recipe
    heldout_greedy.png       final held-out greedy win rates per recipe vs each bot, 95% CIs
    heldout_sampled.png      the same in sampled play (RESULTS.md section 2a)
    elo.png                  Elo with 95% CIs, PokéChamp included
    kl_to_bc.png             KL from the BC policy during training (BC + PPO recipes)
    sparse_vs_shaped.png     sparse vs shaped reward: training win rates per opponent
    cost.png                 ms per decision, ours vs PokéChamp on the same laptop (log scale)
    generalization.png       train-team vs held-out-team win rates per recipe

Training curves show the mean across seeds with a min-max band, smoothed over
SMOOTH iterations because one iteration's win rate is noisy (about ±8 points).
Win-rate CIs are 95% Wilson intervals over the seeds' battles pooled, as in
results/RESULTS.md.

From the repo root:
    .venv\\Scripts\\python.exe scripts/make_figures.py
    .venv\\Scripts\\python.exe scripts/make_figures.py --eval-out results/2026-12-13 --out results/figures
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  #files only, no window

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
import numpy as np  # noqa: E402

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
POKECHAMP_DIR = RESULTS_DIR / "pokechamp"
DEFAULT_OUT = RESULTS_DIR / "figures"

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.eval.pokechamp import read_lines, wilson  # noqa: E402

#Constants
#Recipes in a fixed order, each with a fixed colour (validated categorical slots, light mode)
RECIPES = {
    "bc": ("BC only", "#257de0"),
    "bcppo-sparse": ("BC + PPO sparse", "#f47230"),
    "bcppo-shaped": ("BC + PPO shaped", "#00b894"),
    "scratch-sparse": ("PPO from scratch", "#6a4ce2"),
}
POKECHAMP_COLOR = "#ec4647"
BOTS = {"random": "Random", "maxpower": "Max base power", "heuristic": "Heuristic"}
MODES = ("greedy", "sampled")
SEEDS = (0, 1, 2)
SMOOTH = 5  #iterations in the training curves' moving average
FIGURES = ("training_heuristic", "heldout_greedy", "heldout_sampled", "elo", "kl_to_bc", "sparse_vs_shaped",
           "cost", "generalization")

#Text and axes stay grey; colour only marks identity
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 150,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


#Loading
def read_log(run: str) -> dict[str, np.ndarray]:
    """One run's log.csv as columns of floats (empty cells as NaN)."""
    with open(RUNS_DIR / run / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}


def recipe_curves(recipe: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Battles played so far and one log.csv column per seed of *recipe*.

    Returns
    -------
    battles : np.ndarray
        Cumulative battles at the end of each iteration (the seeds share the schedule).
    values : np.ndarray
        Shape (seeds, iterations), each seed's column smoothed over SMOOTH iterations.
    """
    logs = [read_log(f"{recipe}-s{s}") for s in SEEDS]
    n = min(len(log["battles"]) for log in logs)
    battles = np.cumsum(logs[0]["battles"][:n])
    values = np.array([smooth(log[column][:n]) for log in logs])
    return battles, values


def smooth(values: np.ndarray) -> np.ndarray:
    """Trailing moving average over SMOOTH points (fewer at the start)."""
    out = np.empty_like(values)
    for i in range(len(values)):
        out[i] = np.nanmean(values[max(0, i - SMOOTH + 1):i + 1])
    return out


def agents(recipe: str) -> list[str]:
    """The evaluated agents of *recipe*: "bc", or its three seeds."""
    return ["bc"] if recipe == "bc" else [f"{recipe}-s{s}" for s in SEEDS]


def pooled(eval_out: Path, recipe: str, bot: str, team_set: str, mode: str) -> tuple[float, float, float, int]:
    """Win rate of *recipe*'s seeds pooled, with its Wilson 95% interval: (rate, low, high, battles)."""
    wins = battles = 0
    for agent in agents(recipe):
        cell = json.loads((eval_out / "cells" / f"{agent}__{bot}__{team_set}__{mode}.json").read_text(encoding="utf-8"))
        wins, battles = wins + cell["wins"], battles + cell["battles"]
    low, high = wilson(wins, battles)
    return wins / battles, low, high, battles


def default_eval_out() -> Path:
    """The newest results/<date>/ folder that holds an evaluation (a manifest.json)."""
    folders = sorted(p.parent for p in RESULTS_DIR.glob("*/manifest.json"))
    if not folders:
        raise SystemExit("No evaluation folder (results/<date>/manifest.json); pass --eval-out")
    return folders[-1]


#Figures
def ci_err(stats: list[tuple]) -> np.ndarray:
    """Error-bar lengths (below, above) in points from pooled() results; at 0% or 100% rounding can't go negative."""
    return np.clip(np.array([[s[0] - s[1] for s in stats], [s[2] - s[0] for s in stats]]) * 100, 0, None)


def band_plot(ax: Axes, battles: np.ndarray, values: np.ndarray, color: str, label: str, scale: float = 100.0):
    """Mean across seeds as a line, min-max across seeds as a light band."""
    ax.fill_between(battles, values.min(0) * scale, values.max(0) * scale, color=color, alpha=0.18, linewidth=0)
    ax.plot(battles, values.mean(0) * scale, color=color, label=label)


def end_label(ax: Axes, x: float, y: float, text: str, color: str):
    """A direct label just right of a line's last point, with a dot in the line's colour."""
    ax.plot([x], [y], "o", color=color, markersize=5)
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=TEXT, fontsize=9)


def fig_training_heuristic(eval_out: Path, out: Path):
    """(a) Win rate vs the heuristic bot over training battles, per PPO recipe."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for recipe in ("bcppo-sparse", "bcppo-shaped", "scratch-sparse"):
        name, color = RECIPES[recipe]
        battles, values = recipe_curves(recipe, "win_heuristic")
        band_plot(ax, battles, values, color, name)
    ax.set_xlabel("Training battles (all opponents)")
    ax.set_ylabel("Win rate vs heuristic (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Training win rate vs the heuristic bot (train teams, sampled; mean of 3 seeds, "
                 f"min-max band, {SMOOTH}-iteration average)", loc="left", fontsize=10)
    ax.legend(loc="center right")
    fig.savefig(out / "training_heuristic.png")
    plt.close(fig)


def heldout_bars(eval_out: Path, out: Path, mode: str):
    """Final held-out win rate per recipe vs each bot in one play mode, with pooled Wilson 95% CIs.

    Parameters
    ----------
    eval_out : Path
        Evaluation folder from eval_matrix.py.
    out : Path
        Folder for the PNG; the file is heldout_<mode>.png.
    mode : str
        "greedy" or "sampled".
    """
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.2
    x = np.arange(len(BOTS))
    for i, (recipe, (name, color)) in enumerate(RECIPES.items()):
        stats = [pooled(eval_out, recipe, bot, "heldout", mode) for bot in BOTS]
        rates = np.array([s[0] for s in stats]) * 100
        err = ci_err(stats)
        pos = x + (i - 1.5) * width
        ax.bar(pos, rates, width - 0.03, color=color, label=name, yerr=err, ecolor=TEXT, capsize=2,
               error_kw={"linewidth": 1})
        for p, r in zip(pos, rates):
            ax.annotate(f"{r:.0f}", (p, 1), xytext=(0, 2), textcoords="offset points", ha="center",
                        fontsize=8, color="white", fontweight="bold")
    ax.set_xticks(x, list(BOTS.values()))
    ax.set_ylabel("Win rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Held-out teams, {mode}: win rate vs each bot (95% CI; PPO recipes pool 3 seeds, n=1200; "
                 "BC n=400)", loc="left", fontsize=10)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(out / f"heldout_{mode}.png")
    plt.close(fig)


def fig_heldout_greedy(eval_out: Path, out: Path):
    """(b) Final held-out greedy win rate per recipe vs each bot, with pooled Wilson 95% CIs."""
    heldout_bars(eval_out, out, "greedy")


def fig_heldout_sampled(eval_out: Path, out: Path):
    """Final held-out sampled win rate per recipe vs each bot (RESULTS.md section 2a), with pooled Wilson 95% CIs."""
    heldout_bars(eval_out, out, "sampled")


def agent_color(agent: str) -> str:
    """The recipe colour of an Elo node like "bcppo-sparse-s0[greedy]"; grey for bots, red for PokéChamp."""
    if agent == "pokechamp":
        return POKECHAMP_COLOR
    base = agent.split("[")[0]
    recipe = base if base == "bc" else base.rsplit("-s", 1)[0]
    return RECIPES[recipe][1] if recipe in RECIPES else MUTED


def fig_elo(eval_out: Path, out: Path):
    """(c) Bradley-Terry Elo with bootstrap 95% CIs, every node including PokéChamp."""
    elo = json.loads((eval_out / "elo.json").read_text(encoding="utf-8"))
    ranked = sorted(elo["ratings"], key=lambda a: elo["ratings"][a])
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for y, agent in enumerate(ranked):
        rating, (low, high) = elo["ratings"][agent], elo["ci95"][agent]
        color = agent_color(agent)
        ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round")
        ax.plot([rating], [y], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{rating:.0f}", (high, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(ranked)), ranked)
    ax.set_xlabel("Elo (Random = 1000)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Elo, Bradley-Terry fit with 95% bootstrap CIs\n(PokéChamp from 128 greedy games vs bc and "
                 "bcppo-sparse-s0 only)", loc="left", fontsize=10)
    fig.savefig(out / "elo.png")
    plt.close(fig)


def fig_kl_to_bc(eval_out: Path, out: Path):
    """(d) KL from the frozen BC policy over training, for the BC + PPO recipes."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for recipe in ("bcppo-sparse", "bcppo-shaped"):
        name, color = RECIPES[recipe]
        battles, values = recipe_curves(recipe, "kl_to_bc")
        band_plot(ax, battles, values, color, name, scale=1.0)
        end_label(ax, battles[-1], values.mean(0)[-1], f"{name} {values.mean(0)[-1]:.3f}", color)
    ax.set_xlabel("Training battles")
    ax.set_ylabel("KL(PPO policy, BC policy)")
    ax.set_xticks(range(0, int(battles[-1]) + 1, 2500))
    ax.set_xlim(right=battles[-1] * 1.3)  #room for the end labels
    ax.set_title(f"Drift from the BC policy during training (mean of 3 seeds, min-max band, {SMOOTH}-iteration "
                 f"average; first 5 iterations train the critic only)", loc="left", fontsize=10)
    fig.savefig(out / "kl_to_bc.png")
    plt.close(fig)


def fig_sparse_vs_shaped(eval_out: Path, out: Path):
    """(e) Sparse vs shaped reward: training win rate against each pool opponent."""
    opponents = {"heuristic": "Heuristic", "maxpower": "Max base power", "bc": "Frozen BC"}
    fig, axes = plt.subplots(1, len(opponents), figsize=(11, 3.6), sharey=True)
    for ax, (opponent, label) in zip(axes, opponents.items()):
        for recipe in ("bcppo-sparse", "bcppo-shaped"):
            name, color = RECIPES[recipe]
            battles, values = recipe_curves(recipe, f"win_{opponent}")
            band_plot(ax, battles, values, color, name)
        ax.set_title(f"vs {label}", loc="left")
        ax.set_xlabel("Training battles")
        ax.set_ylim(30, 100)
    axes[0].set_ylabel("Training win rate (%)")
    axes[0].legend(loc="lower right")
    fig.suptitle(f"Sparse vs shaped reward from BC (train teams, sampled; mean of 3 seeds, min-max band, "
                 f"{SMOOTH}-iteration average)", x=0.06, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "sparse_vs_shaped.png")
    plt.close(fig)


def fig_cost(eval_out: Path, out: Path):
    """(f) ms per decision on the same laptop: ours on CPU and CUDA vs PokéChamp, log scale."""
    cost = {d: json.loads((eval_out / "cost" / f"{d}.json").read_text(encoding="utf-8")) for d in ("cpu", "cuda")}
    laptop_gpu = cost["cuda"]["device_name"]
    #Only PokéChamp battles played on this laptop: latency doesn't compare across machines
    records = [r for path in sorted(POKECHAMP_DIR.glob("*.jsonl")) for r in read_lines(path)
               if r.get("gpu") == laptop_gpu]
    ours_pc = [r["our_ms_per_decision"] for r in records if r.get("our_ms_per_decision") is not None]
    theirs = [r["pokechamp_ms_per_decision"] for r in records if r.get("pokechamp_ms_per_decision") is not None]
    rows = [("PokeBot, CPU (cost cell)", cost["cpu"]["ms_per_decision_warm"], RECIPES["bc"][1]),
            ("PokeBot, CUDA (cost cell)", cost["cuda"]["ms_per_decision_warm"], RECIPES["bc"][1]),
            (f"PokeBot vs PokéChamp ({len(ours_pc)} battles)", float(np.mean(ours_pc)), RECIPES["bc"][1]),
            (f"PokéChamp, Llama 3.1 8B ({len(theirs)} battles)", float(np.mean(theirs)), POKECHAMP_COLOR)]
    fig, ax = plt.subplots(figsize=(7.5, 3))
    for y, (label, ms, color) in enumerate(rows):
        ax.barh(y, ms, height=0.6, color=color)
        ax.annotate(f"{ms:,.2f} ms" if ms < 100 else f"{ms / 1000:,.1f} s", (ms, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.5, 3e5)
    ax.set_xlabel("ms per decision (log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Decision cost on one laptop ({laptop_gpu}); PokéChamp is about "
                 f"{np.mean(theirs) / np.mean(ours_pc):,.0f}x slower", loc="left", fontsize=10)
    fig.savefig(out / "cost.png")
    plt.close(fig)


def fig_generalization(eval_out: Path, out: Path):
    """(g) Train-team vs held-out-team win rate per recipe, for each bot and mode, with 95% CIs."""
    fig, axes = plt.subplots(len(MODES), len(BOTS), figsize=(12, 5.5), sharey=True)
    names = [RECIPES[r][0] for r in RECIPES]
    for row, mode in enumerate(MODES):
        for col, bot in enumerate(BOTS):
            ax = axes[row][col]
            for y, recipe in enumerate(RECIPES):
                color = RECIPES[recipe][1]
                train = pooled(eval_out, recipe, bot, "train", mode)
                held = pooled(eval_out, recipe, bot, "heldout", mode)
                ax.plot([held[0] * 100, train[0] * 100], [y, y], color=GRID, linewidth=3, zorder=1)
                for stats, marker, fill in ((train, "o", color), (held, "D", "white")):
                    ax.errorbar(stats[0] * 100, y, xerr=ci_err([stats]),
                                fmt=marker, color=color, markerfacecolor=fill, markersize=7, capsize=2, zorder=2,
                                linewidth=1)
            ax.set_yticks(range(len(names)), names)
            ax.set_xlim(0, 102)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{BOTS[bot]}, {mode}", loc="left")
            if row == len(MODES) - 1:
                ax.set_xlabel("Win rate (%)")
    axes[0][0].invert_yaxis()  #once: every panel shares this y axis, so BC only is on top everywhere
    handles = [plt.Line2D([], [], marker="o", color=MUTED, linestyle="", markersize=7, label="Train teams (8)"),
               plt.Line2D([], [], marker="D", color=MUTED, markerfacecolor="white", linestyle="", markersize=7,
                          label="Held-out teams (4)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Generalization: train vs held-out teams (95% Wilson CIs, seeds pooled)", x=0.06, ha="left",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "generalization.png")
    plt.close(fig)


#Arguments
def parse_args() -> argparse.Namespace:
    """Parse and check the command-line flags."""
    parser = argparse.ArgumentParser(description="Draw the report's figures from the committed results.")
    parser.add_argument("--eval-out", type=Path,
                        help="evaluation folder from eval_matrix.py (default: the newest results/<date>/ "
                             "with a manifest.json)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="folder for the PNG files (default: results/figures)")
    args = parser.parse_args()
    if args.eval_out is None:
        args.eval_out = default_eval_out()
    if not (args.eval_out / "manifest.json").exists():
        parser.error(f"--eval-out {args.eval_out} has no manifest.json")
    return args


#Entry Point
def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    drawers = {"training_heuristic": fig_training_heuristic, "heldout_greedy": fig_heldout_greedy,
               "heldout_sampled": fig_heldout_sampled, "elo": fig_elo,
               "kl_to_bc": fig_kl_to_bc, "sparse_vs_shaped": fig_sparse_vs_shaped, "cost": fig_cost,
               "generalization": fig_generalization}
    for name in FIGURES:
        drawers[name](args.eval_out, args.out)
        print(f"Wrote {args.out / f'{name}.png'}")
    print(f"{len(FIGURES)} figures from {args.eval_out}")


if __name__ == "__main__":
    main()
