# PokeBot Handoff: Setup, Behavior Cloning and PPO

As of 2026-12-03. Behavior cloning (BC) is finished; the next step is PPO. The full technical record is [BC_PLAN.md](BC_PLAN.md).

## Where Things Stand

- **Starting checkpoint:** `models/bc/bc-best/best.pt` (encoder v3, committed to git; best of 3 seeds on val, see [its README](../models/bc/bc-best/README.md)), trained on 11.1M decisions from human Gen 9 OU ladder games rated 1400+. The numbers below are from the earlier `v3-preview` run with the same settings; bc-best's test accuracies are within about 0.1 points of them (its README has its own)
- **Imitation:** picks the human's action 62.7% of the time on the test split (top-3: 92.2%)
- **Play (greedy, 224 battles each):** beats `SimpleHeuristicsPlayer` 94.6% and `MaxBasePowerPlayer` 97.3% of the time
- **Plateau:** four BC experiments came out even (section 10.3 of BC_PLAN.md). The next gains should come from PPO

## Before You Start

Done since this was written:

- [x] BC work merged to `main`, the only branch on GitHub (PPO work goes on `ppo`)
- [x] The model is committed at `models/bc/bc-best/best.pt`, so no retraining is needed
- [x] README setup step 1 fixed
- [x] The Showdown server is pinned to commit `e5d26285a` in `scripts/start_server.ps1` / `.sh`

| | Playing and evaluating | Training |
| --- | --- | --- |
| GPU | Not needed | NVIDIA + CUDA strongly recommended (RTX 5070 used) |
| RAM | 8 GB | About 24 GB+ (BC loads 13.6 GB of shards) |
| Disk | About 1 GB | About 2 GB |
| Software | Python 3.10+ (tested 3.14), Node.js (tested v24), Git | Same |

**Keep the repo out of OneDrive or any synced folder.** Syncing cut off three installs partway on the owner's machine.

## Setup on a Clean Machine

About 15 minutes. Run from the repo root (PowerShell; Mac/Linux in brackets).

1. `git clone https://github.com/ac8736/PokeBot.git`, `cd PokeBot` (`main` is the default branch)
2. (Windows, once) `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
3. `py -m venv .venv` then `.venv\Scripts\Activate.ps1` (`python3 -m venv .venv` then `source .venv/bin/activate`)
4. `python -m pip install --upgrade pip` then `pip install -r requirements.txt`
5. (NVIDIA, Windows) Install the CUDA build of torch. `--force-reinstall` is required, or pip keeps the CPU build. On Linux, PyPI's torch is already the CUDA build, so skip this:
   ```
   python -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
   ```
6. `python scripts/check_env.py` should show `torch: 2.15.0+cu132` and `GPU: yes`
7. In a second terminal: `.\scripts\start_server.ps1` (`bash scripts/start_server.sh`). Ready at `Worker 1 now listening on 0.0.0.0:8000`
8. Tests: `python scripts/check_all.py` runs all of them and prints a PASS / FAIL / SKIP table. One by one:
   - `python scripts/smoke_test.py` prints a winner
   - `python scripts/test_actions.py` ends with `All chosen actions mapped to legal orders.`
   - `python scripts/test_parity.py --n-battles 100` ends with `Live and replayed encodings match.` (the one that matters most)
9. `python scripts/bc_play.py models/bc/bc-best/best.pt --opponents heuristic --modes greedy --n-per-pair 1` should win about 15 of 16

The server is needed for tests, `bc_play.py`, `run_demo.py` and PPO rollouts, not for data or BC training.

## Data Pipeline

About 10 minutes on 16 cores, no server. Only needed to retrain BC or to reuse human data in PPO. Source: the [PokéChamp dataset](https://huggingface.co/datasets/milkkarten/pokechamp).

| Step | Command | Expect |
| --- | --- | --- |
| Download | `python scripts/bc/download.py --delete-shards` | 449,954 / 9,319 / 51,214 battles, 813 MB |
| Replay check | `python scripts/bc/check_replay.py --n 1000` | 0 replay failures |
| Label check | `python scripts/bc/spot_check.py --verify --n 2000` | 116,758 labels, 0 problems |
| Shards | `python scripts/bc/build_dataset.py` | 11,078,810 / 229,335 / 1,248,221 examples, 7.0% skipped |

## Training BC

`python scripts/bc_train.py --run my-run` trains one model in about 18 minutes on an RTX 5070 (about 1.8 minutes an epoch, stops after 9-10 epochs); `python scripts/bc_seeds.py --prefix v3-seed --seeds 0 1 2` reproduces bc-best (three seeds, picked on val). Output: `checkpoints/bc/<run>/{best.pt, last.pt, log.csv, config.json}`.

| Setting | Value |
| --- | --- |
| Losses | Masked cross-entropy + 0.1 × value MSE (`--value-weight`) |
| Best checkpoint / early stopping | Val **policy** loss, patience 2 (`--select-on`). Total loss rises early because the value head overfits |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, 1% warmup, cosine over 20 epochs, grad clip 1.0 |
| Batch | 1024, bfloat16 on CUDA |

Expect val accuracy about 62% and val policy loss about 0.99. Value MSE above 1.0 means the value head is memorizing outcomes. Options: `--max-train 200000 --epochs 2` (quick check), `--init` (fine-tune), `--min-elo`, `--min-rating`, `--hide-prob`.

## Evaluating

Both scripts work on any checkpoint saved with `save_checkpoint`, so PPO checkpoints too.

- **Offline:** `python scripts/bc_eval.py <best.pt>` (no server, ~4 s). Accuracy by decision type, rating and turn, against three baselines. `--split test` is for final numbers only
- **Online:** `python scripts/bc_play.py <best.pt>` (needs server, ~17 s per 112 battles). Win rates against the three bots, greedy and sampled, over 16 team pairings
  - `--opponents <other best.pt>`: head to head, the most sensitive comparison (the bots are near the ceiling)
  - `--n-per-pair 14`: 224 battles per matchup. `--json`: save results. `--save-replays`: HTML replays to watch in a browser

## Results

| Test split (1.25M decisions) | Max base power baseline | v3-preview |
| --- | --- | --- |
| All | 35.3% | **62.7%** |
| Move | 46.8% | 71.8% |
| Tera | 0.0% | 27.4% |
| Voluntary switch | 0.8% | 36.8% |
| Forced switch | 35.4% | 61.9% |

| Opponent (224 battles) | Greedy | Sampled |
| --- | --- | --- |
| `MaxBasePowerPlayer` | 97.3% | 85.3% |
| `SimpleHeuristicsPlayer` | 94.6% | 71.0% |

Value head: predicts the winner 69.3% of the time (62.9% in turns 1-5, 72.9% in turns 16-30). Weak spots: switches, Tera, turns 31+, 1800+ games, the weather/screens team, and sampled play.

## Code Map

| File | What it does | For PPO |
| --- | --- | --- |
| `pokebot/features.py` | `encode_battle(battle)`: 5 arrays, 553 values (12 Pokémon rows, 4 move slots, field) | The observation |
| `pokebot/actions.py` | 14 actions; `legal_action_mask`, `action_to_order` | The action space |
| `pokebot/model.py` | `PolicyValueNet` (14 logits + tanh value, 2.83M params), `act`, `load_checkpoint`, `save_checkpoint` | Actor and critic; save PPO checkpoints with `save_checkpoint` |
| `pokebot/player.py` | `PokeBotPlayer`: poke-env player driven by the network | PPO actor or frozen opponent |
| `pokebot/slots.py`, `pokebot/vocab.py` | Fixed slot orders, fixed embedding ids (never rebuild `vocab.json` under a trained net) | As is |
| `pokebot/bc/` | Log replay, decision extraction, shard loading | Only if mixing in human data |
| `scripts/bc_train.py` | BC training loop | Template (seeding, AMP, logging, checkpoints) |
| `scripts/bc_eval.py`, `scripts/bc_play.py` | Offline and online evaluation | As is |
| `scripts/run_demo.py` | Verbose single battles (`--checkpoint --verbose`) | Debugging |
| `teams/*.txt` | 4 validated Gen 9 OU teams | Training and eval |

Load the starting point: `net, state = load_checkpoint("models/bc/bc-best/best.pt", "cuda")`.

## Continuing With PPO

A suggested plan, not a decided one. Nothing PPO-specific is written yet.

1. **Actor-critic from BC.** Load `models/bc/bc-best/best.pt`. Keep illegal actions masked to -inf and compute log-probs from the masked distribution
2. **Warm up the critic first.** The BC value head is weak (69%). Train it alone for a few iterations before updating the policy
3. **Rollouts on the local server** with many concurrent battles. Record observation, mask, action, log-prob and value per decision. Reward +1 / -1 at the end; any shaping should stay small
4. **Opponents:** the heuristic bot and a frozen BC copy first, then self-play against a pool of past snapshots
5. **Stay close to human play:** a decaying KL penalty toward the frozen BC policy, or BC loss on the human shards mixed in
6. **Measure:** head to head against `bc-best`, sampled play against the heuristic bot (most headroom), and `bc_eval.py` accuracy as a drift check

Pitfalls:

- Checkpoints only load under their encoder version (now 3); changing `features.py` means bumping `ENCODER_VERSION` and retraining BC
- Only 4 teams; add more validated ones (`node pokemon-showdown validate-team gen9ou < team.txt` in `pokemon-showdown/`)
- One Showdown worker may bottleneck large rollouts
- Leads aren't learned (team preview order is random live)
- Sampled play is about 23 points weaker than greedy against the heuristic bot, so early PPO win rates will look low

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `GPU: no`, or torch shows `+cpu` | Setup step 5 with `--force-reinstall` |
| `No module named 'torch.torch_version'` | Install cut off: delete the `torch` folders in `.venv/Lib/site-packages`, reinstall |
| Server: `spawn EFTYPE` or `Cannot find module` | In `pokemon-showdown/`: delete `node_modules`, run `npm ci` |
| `ConnectionRefusedError` then a hang | Start the server |
| `EADDRINUSE ... 8000` | Another server is on port 8000 |
| `the server rejected the team` | Fix the lines named; check with `validate-team` |
| Encoder version mismatch | Rebuild shards / retrain, or check out the matching code |
| No output while training through a pipe | `PYTHONUNBUFFERED=1`, avoid buffered pipes |
| Out of memory loading shards | `--max-train` or `--min-elo 1600` |

Known data issues (small): 12 of 353K train sides fail with `IndexError on |cant|`; Zoroark/Zorua sides (1.6%) are skipped; 7% of decisions are skipped. The dataset states no license; check before publishing anything trained on it.
