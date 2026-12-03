"""
Offline evaluation of behavior cloning checkpoints (milestone 7).

Scores checkpoints and baselines on the same examples of one split, side by side:

    top-1 / top-3 action accuracy, overall and by kind, elo bucket and turn range
    policy loss, value MSE and value sign accuracy by turn range (checkpoints only)

Baselines (BC_PLAN section 5):

    random       uniform over the legal actions (expected accuracy, no sampling noise)
    common       most common human action for this exact legal mask, counted on train
    max_bp       highest base power legal move, as poke-env's MaxBasePowerPlayer
                 (no Tera; ties and states with no legal move fall back to random order)

Use val while developing. The test split is for the final number, once:
    python scripts/bc_eval.py checkpoints/bc/v3-preview/best.pt
    python scripts/bc_eval.py checkpoints/bc/a/best.pt checkpoints/bc/b/best.pt --json out.json
    python scripts/bc_eval.py checkpoints/bc/v3-preview/best.pt --split test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot import features  # noqa: E402
from pokebot.actions import NUM_ACTIONS, SWITCH_START, TERA_START  # noqa: E402
from pokebot.bc.dataset import OBS_KEYS, Filters, batches, check_meta, load_split  # noqa: E402
from pokebot.model import load_checkpoint  # noqa: E402

#Constants
TURN_RANGES = [(1, 5), (6, 15), (16, 30), (31, 10_000)]  #as in bc_train.py
BASE_POWER_COL = features.MOVE_NUM.index("base_power")
MASK_BITS = 1 << np.arange(NUM_ACTIONS)


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline evaluation of BC checkpoints against baselines.")
    parser.add_argument("checkpoints", type=Path, nargs="*", help="checkpoints to score (best.pt files)")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "bc" / "gen9ou")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="split to score (default: val; use test once, for the final number)")
    parser.add_argument("--min-elo", default=None, choices=["1000", "1200", "1400", "1600", "1800"],
                        help="only examples from this elo bucket and up")
    parser.add_argument("--max-examples", type=int, help="only this many examples, for a quick run")
    parser.add_argument("--no-baselines", action="store_true", help="skip the baselines")
    parser.add_argument("--json", type=Path, help="also write every metric to this file")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=0, help="seed for the baselines' random tie-breaks")
    return parser.parse_args()


#Predictors
#Each returns the top-3 actions per example, shape (n, 3), best first. A
#column may repeat an action when fewer than 3 are legal; those can only
#match the label once, since top-3 is "label is among them".
def top3_from_scores(scores: np.ndarray, mask: np.ndarray) -> np.ndarray:
    scores = np.where(mask, scores, -np.inf)
    return np.argsort(-scores, axis=1, kind="stable")[:, :3]


def random_expected(data) -> dict:
    """Expected top-1 / top-3 accuracy of a uniform random legal pick, per example."""
    legal = data["mask"].sum(1).astype(np.float64)
    return {"top1": 1.0 / legal, "top3": np.minimum(3.0, legal) / legal}


def most_common_top3(data, train, rng) -> np.ndarray:
    """The 3 most common human actions on train for each example's exact legal mask."""
    train_pattern = train["mask"].astype(np.int64) @ MASK_BITS
    flat = train_pattern * NUM_ACTIONS + train["action"].astype(np.int64)
    counts = np.bincount(flat, minlength=(1 << NUM_ACTIONS) * NUM_ACTIONS).reshape(-1, NUM_ACTIONS).astype(np.float64)
    overall = counts.sum(0)
    pattern = data["mask"].astype(np.int64) @ MASK_BITS
    #Masks never seen on train fall back to overall action frequency, then random
    scores = counts[pattern] + 1e-3 * overall / overall.sum() + 1e-9 * rng.random((len(pattern), NUM_ACTIONS))
    return top3_from_scores(scores, data["mask"])


def max_base_power_top3(data, rng) -> np.ndarray:
    """Highest base power legal plain move first, then everything else in random order."""
    n = len(data["action"])
    scores = rng.random((n, NUM_ACTIONS))  #in [0, 1): ranks the non-moves and breaks ties
    base_power = data["moves_num"][:, :, BASE_POWER_COL].astype(np.float64)  #base power / 150
    scores[:, :TERA_START] += 10.0 + base_power  #plain moves above everything else, by base power
    return top3_from_scores(scores, data["mask"])


@torch.no_grad()
def model_outputs(path: Path, data, device) -> dict:
    """Top-3 actions, per-example policy loss and value for one checkpoint."""
    net, state = load_checkpoint(path, device)
    amp = device.type == "cuda"
    top3, losses, values = [], [], []
    for batch in batches(data, 8192, device, shuffle=False):
        obs = {key: batch[key] for key in OBS_KEYS}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits, value = net(obs)
        logits = logits.float().masked_fill(~batch["mask"], float("-inf"))
        top3.append(logits.topk(3, dim=-1).indices.cpu())
        losses.append(F.cross_entropy(logits, batch["action"], reduction="none").cpu())
        values.append(value.float().cpu())
    return {
        "top3": torch.cat(top3).numpy(),
        "policy_loss": torch.cat(losses).numpy(),
        "value": torch.cat(values).numpy(),
        "epoch": state.get("epoch"),
    }


#Metrics
def groups(data, kinds, elo_buckets) -> dict[str, np.ndarray]:
    """Boolean selectors: all, by kind, by elo bucket, by turn range."""
    out = {"all": np.ones(len(data["action"]), dtype=bool)}
    for i, kind in enumerate(kinds):
        out[f"kind/{kind}"] = data["kind"] == i
    for i, bucket in enumerate(elo_buckets):
        sel = data["elo"] == i
        if sel.any():
            out[f"elo/{bucket}"] = sel
    for lo, hi in TURN_RANGES:
        label = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
        out[f"turn/{label}"] = (data["turn"] >= lo) & (data["turn"] <= hi)
    return out


def accuracy_metrics(hit1: np.ndarray, hit3: np.ndarray, sel: dict[str, np.ndarray]) -> dict:
    out = {}
    for name, s in sel.items():
        out[f"top1/{name}"] = float(hit1[s].mean())
        out[f"top3/{name}"] = float(hit3[s].mean())
    return out


def score_top3(top3: np.ndarray, action: np.ndarray, sel) -> dict:
    hit1 = top3[:, 0] == action
    hit3 = (top3 == action[:, None]).any(1)
    return accuracy_metrics(hit1, hit3, sel)


def value_metrics(value: np.ndarray, outcome: np.ndarray, sel) -> dict:
    out = {"value_mse/all": float(((value - outcome) ** 2).mean())}
    sign = (value > 0) == (outcome > 0)
    for name, s in sel.items():
        if name == "all" or name.startswith("turn/"):
            out[f"value_sign/{name}"] = float(sign[s].mean())
    return out


#Report
def print_table(results: dict[str, dict], sel: dict[str, np.ndarray]):
    names = list(results)
    width = max(10, *(len(n) for n in names))
    header = f"{'':22s}{'n':>10s}  " + "  ".join(f"{n:>{width}s}" for n in names)

    def row(label: str, key: str, count: int | None = None, fmt: str = "{:.3f}"):
        cells = [fmt.format(results[n][key]) if key in results[n] else "-" for n in names]
        n_text = f"{count:,}" if count is not None else ""
        print(f"{label:22s}{n_text:>10s}  " + "  ".join(f"{c:>{width}s}" for c in cells))

    for metric in ("top1", "top3"):
        print(f"\n=== {'Top-1' if metric == 'top1' else 'Top-3'} accuracy ===")
        print(header)
        for name, s in sel.items():
            row(name, f"{metric}/{name}", int(s.sum()))
    if any("policy_loss" in r for r in results.values()):
        print("\n=== Policy and value (checkpoints) ===")
        print(header)
        row("policy loss", "policy_loss", fmt="{:.4f}")
        row("value MSE", "value_mse/all", fmt="{:.4f}")
        for name, s in sel.items():
            if name == "all" or name.startswith("turn/"):
                row(f"value sign {name}", f"value_sign/{name}", int(s.sum()))


#Entry Point
def main():
    args = parse_args()
    if not args.checkpoints and args.no_baselines:
        sys.exit("Nothing to score: give a checkpoint or drop --no-baselines.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    rng = np.random.default_rng(args.seed)

    meta = check_meta(args.data)
    filters = Filters(min_elo=args.min_elo)
    data = load_split(args.data, args.split, filters, args.max_examples)
    sel = groups(data, meta["kinds"], meta["elo_buckets"])
    print(f"Scoring {len(data['action']):,} {args.split} examples on {device}")

    results: dict[str, dict] = {}
    if not args.no_baselines:
        expected = random_expected(data)
        results["random"] = accuracy_metrics(expected["top1"], expected["top3"], sel)
        train = load_split(args.data, "train", filters, keys=["mask", "action"])
        results["common"] = score_top3(most_common_top3(data, train, rng), data["action"], sel)
        del train
        results["max_bp"] = score_top3(max_base_power_top3(data, rng), data["action"], sel)

    for path in args.checkpoints:
        out = model_outputs(path, data, device)
        name = path.parent.name if path.name == "best.pt" else path.stem
        r = score_top3(out["top3"], data["action"], sel)
        r["policy_loss"] = float(out["policy_loss"].mean())
        r.update(value_metrics(out["value"], data["outcome"].astype(np.float32), sel))
        r["epoch"] = out["epoch"]
        results[name] = r

    print_table(results, sel)
    if args.json:
        args.json.write_text(json.dumps({"split": args.split, "examples": len(data["action"]),
                                         "min_elo": args.min_elo, "results": results}, indent=1))
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
