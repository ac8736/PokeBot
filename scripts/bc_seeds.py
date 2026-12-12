import argparse
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-seed BC training and val-based selection.")
    parser.add_argument("--prefix", default="v3-seed", help="run names are <prefix><seed>")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "bc" / "gen9ou")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "checkpoints" / "bc")
    parser.add_argument("--export", type=Path, default=PROJECT_ROOT / "models" / "bc",
                        help="the winner is copied to <export>/<name>/")
    parser.add_argument("--name", default="bc-best", help="folder name of the exported winner")
    parser.add_argument("--select-on", choices=["policy_loss", "acc"], default="policy_loss",
                        help="val metric that picks the winner (policy_loss: lower is better; acc: higher)")
    parser.add_argument("--skip-train", action="store_true", help="runs already exist, only select and evaluate")
    parser.add_argument("train_args", nargs=argparse.REMAINDER,
                        help="after --, extra arguments passed to bc_train.py")
    return parser.parse_args()


def run(cmd: list[str]):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def main():
    args = parse_args()
    extra = [a for a in args.train_args if a != "--"]
    py = sys.executable
    runs = {seed: args.out / f"{args.prefix}{seed}" for seed in args.seeds}

    if not args.skip_train:
        for seed, run_dir in runs.items():
            if (run_dir / "best.pt").exists() and not (run_dir / "last.pt").exists():
                sys.exit(f"{run_dir} looks incomplete; remove it first.")
            # An interrupted run resumes from last.pt; bc_train.py exits at once if it already finished.
            resume = ["--resume"] if (run_dir / "last.pt").exists() else []
            run([py, "scripts/bc_train.py", "--run", run_dir.name, "--seed", str(seed),
                 "--data", str(args.data), "--out", str(args.out), *resume, *extra])

    # Score every seed on val, then pick on val only.
    val_json = args.out / f"{args.prefix}val.json"
    run([py, "scripts/bc_eval.py", *(str(r / "best.pt") for r in runs.values()), "--split", "val",
         "--data", str(args.data), "--no-baselines", "--json", str(val_json)])
    val = json.loads(val_json.read_text())["results"]

    key = "policy_loss" if args.select_on == "policy_loss" else "top1/all"
    better = min if args.select_on == "policy_loss" else max
    scores = {seed: val[run_dir.name][key] for seed, run_dir in runs.items()}
    best_seed = better(scores, key=scores.get)
    best_dir = runs[best_seed]

    print(f"\n=== Validation ({json.loads(val_json.read_text())['examples']:,} examples) ===")
    print(f"{'run':16s}{'epoch':>6s}{'policy loss':>13s}{'top1':>8s}{'top3':>8s}{'value sign':>12s}")
    for seed, run_dir in runs.items():
        r = val[run_dir.name]
        mark = "  <- best" if seed == best_seed else ""
        print(f"{run_dir.name:16s}{r['epoch']:>6d}{r['policy_loss']:>13.4f}{r['top1/all']:>8.4f}"
              f"{r['top3/all']:>8.4f}{r['value_sign/all']:>12.4f}{mark}")
    if len(runs) > 1:
        for metric in ("policy_loss", "top1/all"):
            vals = [val[r.name][metric] for r in runs.values()]
            print(f"  {metric}: mean {statistics.mean(vals):.4f}  std {statistics.stdev(vals):.4f}")

    # Test split: only the chosen model, once.
    test_json = best_dir / "eval_test.json"
    run([py, "scripts/bc_eval.py", str(best_dir / "best.pt"), "--split", "test",
         "--data", str(args.data), "--json", str(test_json)])

    export = args.export / args.name
    export.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_dir / "best.pt", export / "best.pt")
    for name in ("config.json", "log.csv"):
        shutil.copy2(best_dir / name, export / name)
    shutil.copy2(test_json, export / "eval_test.json")
    selection = {
        "chosen_run": best_dir.name,
        "chosen_seed": best_seed,
        "selected_on": f"val {key}",
        "val": {runs[s].name: val[runs[s].name] for s in runs},
    }
    (export / "selection.json").write_text(json.dumps(selection, indent=1))
    test = json.loads(test_json.read_text())["results"][best_dir.name]
    print(f"\nChose {best_dir.name} (seed {best_seed}) on val {key}. "
          f"Test top1 {test['top1/all']:.4f}, top3 {test['top3/all']:.4f}. Exported to {export}")


if __name__ == "__main__":
    main()
