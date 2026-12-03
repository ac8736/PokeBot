"""
Train the policy/value network on human Gen 9 OU decisions (milestone 6).

Reads the shards from scripts/bc/build_dataset.py and trains with:

    policy  cross-entropy on masked logits (illegal actions get -inf)
    value   MSE between the tanh value and the battle's outcome (+1 / -1)
    AdamW, linear warmup then cosine decay, early stopping on validation policy loss
    (--select-on; the value head overfits early, since every example of a battle shares its outcome)

Writes checkpoints/bc/<run>/:

    best.pt     weights with the lowest validation --select-on loss (load with model.load_checkpoint)
    last.pt     latest weights plus optimizer state, for --resume
    log.csv     one row per epoch: train and val loss, accuracy, value MSE
    config.json the arguments

Run from the repo root with the venv active:
    python scripts/bc_train.py --run base
    python scripts/bc_train.py --run quick --max-train 200000 --epochs 2
    python scripts/bc_train.py --run ft1600 --init checkpoints/bc/base/best.pt --min-elo 1600 --lr 1e-4
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#Lets this script import the pokebot package from the repo root
sys.path.insert(0, str(PROJECT_ROOT))

from pokebot.bc.dataset import OBS_KEYS, Filters, batches, check_meta, hide_own_info, load_split  # noqa: E402
from pokebot.model import PolicyValueNet, load_checkpoint, save_checkpoint  # noqa: E402

#Constants
TURN_RANGES = [(1, 5), (6, 15), (16, 30), (31, 10_000)]


#Arguments
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Behavior cloning training.")
    parser.add_argument("--run", required=True, help="run name: checkpoints go to checkpoints/bc/<run>")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "bc" / "gen9ou")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "checkpoints" / "bc")
    #Data
    parser.add_argument("--min-elo", default=None, choices=["1000", "1200", "1400", "1600", "1800"],
                        help="lowest elo bucket trained on (default: everything in the shards, 1400+)")
    parser.add_argument("--min-rating", type=int, help="lowest side rating trained on (drops unknown ratings)")
    parser.add_argument("--rated-only", action="store_true", help="ladder battles only (drop challenges)")
    parser.add_argument("--max-train", type=int, help="only this many training examples, for quick runs")
    parser.add_argument("--max-val", type=int, help="only this many validation examples")
    parser.add_argument("--hide-prob", type=float, default=0.0,
                        help="chance to hide each known own item/ability/benched move (augmentation)")
    #Optimization
    parser.add_argument("--epochs", type=int, default=20, help="most epochs (early stopping usually ends sooner)")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup", type=float, default=0.01, help="fraction of steps spent warming up")
    parser.add_argument("--value-weight", type=float, default=0.1,
                        help="value loss weight (kept small: the value head overfits to battle outcomes)")
    parser.add_argument("--select-on", choices=["policy_loss", "loss"], default="policy_loss",
                        help="validation metric for best.pt and early stopping (default: policy_loss)")
    parser.add_argument("--patience", type=int, default=2, help="epochs without val improvement before stopping")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="bfloat16 autocast on CUDA (default: on)")
    #Starting points
    parser.add_argument("--init", type=Path, help="start from these weights (fresh optimizer), e.g. to fine-tune")
    parser.add_argument("--resume", action="store_true", help="continue this run from its last.pt")
    #Misc
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=200, help="steps between progress lines")
    return parser.parse_args()


#Helpers
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lr_at(step: int, total: int, warmup: int, base: float) -> float:
    """Linear warmup to *base*, then cosine decay to 0."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def forward_losses(net, batch, value_weight: float, amp: bool):
    """Masked logits, value, and the three losses for one batch."""
    obs = {key: batch[key] for key in OBS_KEYS}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits, value = net(obs)
    logits = logits.float().masked_fill(~batch["mask"], float("-inf"))
    policy_loss = F.cross_entropy(logits, batch["action"])
    value_loss = F.mse_loss(value.float(), batch["outcome"])
    return logits, value.float(), policy_loss, value_loss, policy_loss + value_weight * value_loss


#Evaluation
@torch.no_grad()
def evaluate(net, data, args, device) -> dict:
    """Validation losses and accuracies, overall and by kind, elo bucket and turn range."""
    net.eval()
    sums = defaultdict(float)
    for batch in batches(data, 4096, device, shuffle=False):
        logits, value, policy_loss, value_loss, _ = forward_losses(net, batch, args.value_weight, args.amp)
        n = len(batch["action"])
        top3 = logits.topk(3, dim=-1).indices
        correct = (top3[:, 0] == batch["action"]).float()
        correct3 = (top3 == batch["action"].unsqueeze(-1)).any(-1).float()
        value_sign = ((value > 0) == (batch["outcome"] > 0)).float()
        sums["n"] += n
        sums["policy_loss"] += policy_loss.item() * n
        sums["value_loss"] += value_loss.item() * n
        sums["acc"] += correct.sum().item()
        sums["top3"] += correct3.sum().item()
        sums["value_sign"] += value_sign.sum().item()
        groups = {"kind": (batch["kind"], args.kinds), "elo": (batch["elo"], args.elo_buckets)}
        for name, (codes, labels) in groups.items():
            for code in codes.unique().tolist():
                sel = codes == code
                label = labels[code]
                sums[f"n/{name}/{label}"] += sel.sum().item()
                sums[f"acc/{name}/{label}"] += correct[sel].sum().item()
        for lo, hi in TURN_RANGES:
            sel = (batch["turn"] >= lo) & (batch["turn"] <= hi)
            label = f"{lo}-{hi}" if hi < 10_000 else f"{lo}+"
            sums[f"n/turn/{label}"] += sel.sum().item()
            sums[f"acc/turn/{label}"] += correct[sel].sum().item()
            sums[f"value_sign/turn/{label}"] += value_sign[sel].sum().item()
    net.train()

    n = sums["n"]
    metrics = {key: sums[key] / n for key in ("policy_loss", "value_loss", "acc", "top3", "value_sign")}
    metrics["loss"] = metrics["policy_loss"] + args.value_weight * metrics["value_loss"]
    for key, total in sums.items():
        if key.startswith("n/"):
            group = key[2:]
            metrics[f"acc/{group}"] = sums[f"acc/{group}"] / total
            if f"value_sign/{group}" in sums:
                metrics[f"value_sign/{group}"] = sums[f"value_sign/{group}"] / total
    return metrics


def print_breakdown(metrics: dict):
    for prefix in ("acc/kind/", "acc/elo/", "acc/turn/"):
        parts = [f"{k[len(prefix):]} {v:.3f}" for k, v in metrics.items() if k.startswith(prefix)]
        print(f"    {prefix[:-1]:9s} " + "   ".join(parts))
    parts = [f"{k[len('value_sign/turn/'):]} {v:.3f}" for k, v in metrics.items() if k.startswith("value_sign/turn/")]
    print("    value sign by turn " + "   ".join(parts))


#Entry Point
def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    args.amp = args.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    run_dir = args.out / args.run
    if run_dir.exists() and (run_dir / "last.pt").exists() and not args.resume:
        sys.exit(f"{run_dir} already has a run. Pass --resume to continue it, or pick another --run.")
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = check_meta(args.data)
    args.kinds, args.elo_buckets = meta["kinds"], meta["elo_buckets"]
    filters = Filters(min_elo=args.min_elo, min_rating=args.min_rating, rated_only=args.rated_only)
    print(f"Device: {device}   shards built from elo {meta['min_elo']}+   filters: {filters}")
    start = time.perf_counter()
    train = load_split(args.data, "train", filters, args.max_train)
    val = load_split(args.data, "val", filters, args.max_val)
    print(f"Loaded {len(train['action']):,} train / {len(val['action']):,} val examples "
          f"in {time.perf_counter() - start:.0f}s")

    net = PolicyValueNet().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train["action"]) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(args.warmup * total_steps))
    first_epoch, step, best_loss, bad_epochs = 0, 0, float("inf"), 0

    if args.resume:
        state = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first_epoch, step = state["epoch"] + 1, state["step"]
        best_loss, bad_epochs = state["best_loss"], state["bad_epochs"]
        print(f"Resuming {args.run} at epoch {first_epoch}")
    elif args.init:
        init_net, _ = load_checkpoint(args.init, device)
        net.load_state_dict(init_net.state_dict())
        print(f"Starting from {args.init}")

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("kinds", "elo_buckets")}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, {steps_per_epoch:,} steps/epoch")

    log_path = run_dir / "log.csv"
    log_fields = ["epoch", "step", "lr", "train_loss", "train_policy_loss", "train_value_loss", "train_acc",
                  "val_loss", "val_policy_loss", "val_value_loss", "val_acc", "val_top3", "val_value_sign",
                  "seconds"]
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(log_fields)

    rng = np.random.default_rng(args.seed + first_epoch)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    net.train()
    for epoch in range(first_epoch, args.epochs):
        epoch_start = time.perf_counter()
        sums = defaultdict(float)
        for i, batch in enumerate(batches(train, args.batch_size, device, rng=rng)):
            lr = lr_at(step, total_steps, warmup_steps, args.lr)
            for group in optimizer.param_groups:
                group["lr"] = lr
            hide_own_info(batch, args.hide_prob, gen)
            logits, _, policy_loss, value_loss, loss = forward_losses(net, batch, args.value_weight, args.amp)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            optimizer.step()
            step += 1

            n = len(batch["action"])
            sums["n"] += n
            sums["loss"] += loss.item() * n
            sums["policy_loss"] += policy_loss.item() * n
            sums["value_loss"] += value_loss.item() * n
            sums["acc"] += (logits.argmax(-1) == batch["action"]).sum().item()
            if (i + 1) % args.log_every == 0:
                rate = sums["n"] / (time.perf_counter() - epoch_start)
                print(f"  epoch {epoch} step {i + 1}/{steps_per_epoch}  loss {sums['loss'] / sums['n']:.4f}  "
                      f"acc {sums['acc'] / sums['n']:.3f}  lr {lr:.2e}  {rate:,.0f} ex/s", flush=True)

        train_metrics = {k: sums[k] / sums["n"] for k in ("loss", "policy_loss", "value_loss", "acc")}
        val_metrics = evaluate(net, val, args, device)
        seconds = time.perf_counter() - epoch_start
        print(f"Epoch {epoch}: train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.3f} | "
              f"val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.3f} top3 {val_metrics['top3']:.3f} "
              f"value MSE {val_metrics['value_loss']:.3f} sign {val_metrics['value_sign']:.3f}  ({seconds / 60:.1f} min)")
        print_breakdown(val_metrics)

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, step, f"{lr:.3e}",
                *(f"{train_metrics[k]:.5f}" for k in ("loss", "policy_loss", "value_loss", "acc")),
                *(f"{val_metrics[k]:.5f}" for k in ("loss", "policy_loss", "value_loss", "acc", "top3", "value_sign")),
                f"{seconds:.0f}",
            ])

        improved = val_metrics[args.select_on] < best_loss
        if improved:
            best_loss, bad_epochs = val_metrics[args.select_on], 0
            save_checkpoint(run_dir / "best.pt", net, epoch=epoch, val=val_metrics, config=config)
            print(f"  saved best.pt (val {args.select_on} {best_loss:.4f})")
        else:
            bad_epochs += 1
        save_checkpoint(run_dir / "last.pt", net, epoch=epoch, step=step, val=val_metrics, config=config,
                        optimizer=optimizer.state_dict(), best_loss=best_loss, bad_epochs=bad_epochs)
        if bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping.")
            break

    print(f"\nBest val {args.select_on} {best_loss:.4f}. Checkpoints in {run_dir}")


if __name__ == "__main__":
    main()
