# PokeBot

# Repository Contents

| Path                       | Description                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------------- |
| `pokebot/accounts.py`      | `unique_account()`, which gives every run fresh Showdown usernames with a random suffix           |
| `pokebot/slots.py`         | Fixed move, team and opponent slot orders shared by the features and the action space            |
| `pokebot/features.py`      | `encode_battle()`, which turns a battle into id arrays (for embeddings) and number arrays         |
| `pokebot/vocab.py`         | Fixed ids for species, moves, items, abilities and types, from `pokebot/data/vocab.json`          |
| `pokebot/actions.py`       | 14-action space: `legal_action_mask()`, `action_to_order()` and `action_name()`                   |
| `pokebot/model.py`         | `PolicyValueNet` (embeddings, Pokémon and move encoders, 14 policy logits, tanh value) and `act()` |
| `pokebot/teams.py`         | `load_team()` for Showdown team files, the default team per format, and the train/held-out team sets |
| `pokebot/player.py`        | `PokeBotPlayer`, a poke-env `Player` driven by the network, with verbose logs and decision timing |
| `scripts/run_demo.py`      | The demo: PokeBot vs one of poke-env's bots, with a summary at the end                            |
| `scripts/play_human.py`    | Play against PokeBot yourself: it waits for your challenge from the Showdown web client           |
| `scripts/check_env.py`     | Checks the Python environment (package versions, GPU)                                             |
| `scripts/smoke_test.py`    | One battle between two built-in poke-env bots, to check the server works                          |
| `scripts/test_actions.py`  | Checks the action mask, action-to-order mapping and slot orders over 3 battles                    |
| `scripts/check_all.py`     | Runs every check below and prints a PASS / FAIL / SKIP table; writes `results/checks/last.json`   |
| `scripts/bc/download.py`   | Downloads the PokéChamp dataset and keeps one format (gen9ou) for behavior cloning                |
| `scripts/bc/build_vocab.py` | Rebuilds `pokebot/data/vocab.json` (only when starting fresh: it changes the ids)               |
| `scripts/test_parity.py`   | Checks live battles and their replayed logs encode identically                                    |
| `scripts/bc/check_replay.py` | Replays sample battles from both sides and reports failures by reason                           |
| `pokebot/bc/replay.py`     | Cleans PokéChamp logs and replays them through poke-env from either side, with our team filled in |
| `pokebot/bc/extract.py`    | Finds each decision in a log and turns it into a training example (state, legal actions, label)   |
| `scripts/bc/build_dataset.py` | Builds the behavior cloning shards in `data/bc/` from the filtered battles                     |
| `scripts/bc/spot_check.py` | Shows extracted decisions next to the log; `--verify` checks every label against the log          |
| `pokebot/bc/dataset.py`    | Loads the shards for training (with rating filters) and the own-team hiding augmentation           |
| `scripts/bc_train.py`      | Trains the network on the shards (behavior cloning), writes `checkpoints/bc/<run>/`               |
| `scripts/bc_seeds.py`      | Trains BC with several seeds, picks the best on val and scores it once on test                    |
| `scripts/bc_eval.py`       | Offline evaluation: action accuracy and value metrics of checkpoints against three baselines      |
| `scripts/bc_play.py`       | Online evaluation: win rates against poke-env's bots or another checkpoint; can save HTML replays |
| `pokebot/ppo/rollout.py`   | Plays PPO rollouts on the server and records every decision (observation, mask, action, log-prob, value) |
| `pokebot/ppo/buffer.py`    | Rollout buffer and GAE                                                                            |
| `pokebot/ppo/losses.py`    | Masked policy math and the PPO update (clipped ratio, value loss, entropy, KL to BC)               |
| `pokebot/ppo/reward.py`    | Sparse and potential-based shaped rewards                                                         |
| `pokebot/ppo/opponents.py` | The opponent pool (heuristic, max power, random, frozen BC) with sampling weights                 |
| `scripts/ppo_train.py`     | Trains one PPO run, from BC or from scratch; resumable; writes `checkpoints/ppo/<run>/`           |
| `scripts/ppo_seeds.py`     | Trains every recipe x seed, skipping finished runs and refusing ones with other settings          |
| `scripts/test_ppo.py`      | PPO tests: masked math, GAE, critic warm-up, resume, shaped reward, a golden update, short live runs |
| `pokebot/eval/matchup.py`  | Plays one agent against one opponent over team pairings (shared by `bc_play.py` and `eval_matrix.py`) |
| `pokebot/eval/elo.py`      | Bradley-Terry Elo fit with bootstrap intervals                                                    |
| `pokebot/eval/pokechamp.py` | `load_pokechamp_results()`: wins, losses, timeouts, errors and latency from the PokéChamp JSONL  |
| `scripts/eval_matrix.py`   | The evaluation matrix (every agent vs every bot), Elo round robin, decision cost and `results/RESULTS.md` |
| `scripts/overnight.py`     | The unattended overnight job: servers, calibration, plan, PPO training, evaluation                |
| `scripts/make_figures.py`  | Draws the report figures in `results/figures/` from the committed results                         |
| `scripts/vs_pokechamp.py`  | Our side of the PokéChamp head-to-head; one JSON line per battle in `results/pokechamp/`          |
| `scripts/pokechamp/`       | PokéChamp's side and its launcher; [its README](scripts/pokechamp/README.md) has the setup         |
| `docs/BC_PLAN.md`          | Plan for behavior cloning, with status and results                                                |
| `models/bc/bc-best/`       | The behavior cloning model (`best.pt`, encoder v3) with its config, training log and test results |
| `models/ppo/bcppo-sparse-s0/` | The PPO model PokéChamp played (`best.pt`, final weights of BC + PPO sparse, seed 0), config and log |
| `results/RESULTS.md`       | Every result: win-rate tables, Elo, cost, BC sanity check (written by `eval_matrix.py`)           |
| `results/2026-12-13/`      | The evaluation: one JSON per matrix, Elo and cost cell, plus `manifest.json`, `elo.json`, `cost.json` |
| `results/runs/`            | `config.json` and `log.csv` of all 9 PPO runs                                                     |
| `results/pokechamp/`       | PokéChamp head-to-head results, one JSONL per agent (`serve/` has PokéChamp's own per-battle side) |
| `results/figures/`         | The report figures (PNG)                                                                          |
| `scripts/start_server.ps1` | Sets up and starts the local Showdown server (Windows PowerShell)                                 |
| `scripts/start_server.sh`  | Sets up and starts the local Showdown server (Mac/Linux)                                          |
| `teams/sample_gen9ou.txt`  | Default Gen 9 OU team                                                                             |
| `teams/weather_screens_gen9ou.txt` | Second OU team (rain, sand, terrain, screens), used by the parity test                   |
| `teams/bulky_offense_gen9ou.txt` | Third OU team (Great Tusk, Iron Valiant, Raging Bolt, ...), used by `bc_play.py`           |
| `teams/balance_gen9ou.txt` | Fourth OU team (Toxapex, Garganacl, Blissey, Dondozo, ...), used by `bc_play.py`                   |
| `teams/*_gen9ou.txt`       | Eight more OU teams (hyper offense, stall, sand, volt-turn, sun, hazard stack, bulky setup, sticky webs) |
| `teams/splits.json`        | Which 8 teams PPO trains on and which 4 are held out for evaluation                               |
| `tests/fixtures/`          | Small saved inputs for the offline checks (PokéChamp JSONL, a quick evaluation's output)          |
| `pokemon-showdown/`        | Local Showdown server, cloned by the start script on first run (not committed)                    |
| `requirements.txt`         | Python dependencies                                                                               |

# Overview

PokeBot is a reinforcement learning agent for Pokémon Showdown's Gen 9 OU format, built on [poke-env](https://github.com/hsahovic/poke-env) and playing against a local Showdown server. A policy/value network is first trained with behavior cloning (BC) on human ladder games, then fine-tuned with PPO against a pool of bots. We compare BC + PPO with PPO from scratch and BC alone at the same budget (15,000 battles per run, 3 seeds per recipe), with a sparse and a shaped reward, on teams held out from training, and play the BC and BC + PPO models against [PokéChamp](https://github.com/sethkarten/pokechamp), an LLM minimax agent.

**Note:** Without `--checkpoint` the demo uses an **untrained network with random weights**, which runs the whole pipeline end to end but doesn't play well. The BC model (trained on human Gen 9 OU ladder games, see [docs/BC_PLAN.md](docs/BC_PLAN.md)) picks the human's action 62.6% of the time on held-out games and is committed at `models/bc/bc-best/best.pt` ([its README](models/bc/bc-best/README.md) has the full results). The PPO model PokéChamp played is committed at `models/ppo/bcppo-sparse-s0/best.pt`; other checkpoints go in the git-ignored `checkpoints/`. The results are in [Results](#results) and [results/RESULTS.md](results/RESULTS.md).

# Instructions

## Requirements

- Python 3.10+ (tested on 3.14; the demo also on 3.12)
- Node.js, which runs the Showdown server (tested on v22 and v24). Check with `node --version`
- Git, which the server script uses to clone the server
- Keep the repo out of OneDrive or any synced folder: syncing cut off three installs partway on one of our machines

| | Playing and evaluating | BC training | PPO training |
| --- | --- | --- | --- |
| GPU | Not needed | NVIDIA + CUDA strongly recommended (RTX 5070 used) | Not needed (the update runs on the CPU) |
| RAM | 8 GB | About 24 GB+ (BC loads 13.6 GB of shards) | 8 GB per run |
| Disk | About 1 GB | About 2 GB | About 1 GB per run (checkpoints) |

## Setup

Run everything from the repo root.

1. Clone the repo (`main` is the default branch)
   ```
   git clone https://github.com/ac8736/PokeBot.git
   cd PokeBot
   ```
2. (Windows only) Allow PowerShell to run local scripts. Windows blocks `.ps1` files by default, including the venv's activate script and `start_server.ps1`. Only needed once
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
3. Create and activate the virtual environment. Activate it again in every new terminal; your prompt should start with `(.venv)`
   1. Windows: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`. Use `py`, not `python`, for this step: on many Windows machines `python` is a Microsoft Store shortcut until a venv is active
   2. Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install the Python packages
   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Check the environment with `python scripts/check_env.py`. It should print the Python, poke-env, torch and numpy versions and whether torch can see a GPU
6. (Optional, NVIDIA GPU, Windows) On Windows `requirements.txt` installs the CPU build of torch; on Linux PyPI's torch is already the CUDA build, so skip this step there. For the GPU build on Windows, run the line below (CUDA 13.2 build; `nvidia-smi` must report "CUDA Version" 13.2 or higher; see [pytorch.org](https://pytorch.org/get-started/locally/) for other versions). `--force-reinstall` matters: without it pip keeps the CPU build, since the version number is the same. `check_env.py` should then show `torch: 2.15.0+cu132` and `GPU: yes`
   ```
   python -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
   ```

Without activating the venv, every command also works as `.venv\Scripts\python.exe scripts/...` (Windows) or `.venv/bin/python scripts/...` (Mac/Linux).

## Starting the server

Start the server in a second terminal, since it keeps running:

- Windows: `.\scripts\start_server.ps1`
- Mac/Linux: `bash scripts/start_server.sh`

Both scripts work from any directory and do the same thing:

1. Clone [smogon/pokemon-showdown](https://github.com/smogon/pokemon-showdown) into `pokemon-showdown/` at the repo root (git-ignored), if it isn't there yet
2. Check out the pinned commit `e5d26285a` (fetching it first if the clone doesn't have it)
3. Run `npm install` if `node_modules` is missing or `package-lock.json` changed since the last install
4. Copy `config/config-example.js` to `config/config.js` if it doesn't exist, and turn on battle logs
5. Start the server with `node pokemon-showdown start --no-security 8000`, or on the port given as the first argument

The first start takes a few minutes; later starts go straight to the server. It's ready when it prints `Worker 1 now listening on 0.0.0.0:8000`. Battles can be watched at <http://localhost:8000>, and Ctrl+C stops the server. `--no-security` turns off login and rate limits so local bots can battle freely, so only use it on a local server.

- **Pinned version:** both scripts keep the server at Showdown commit `e5d26285a` (`$ShowdownCommit` in `start_server.ps1`, `SHOWDOWN_COMMIT` in `start_server.sh`; change both together), so every machine plays by the same rules
- **More servers:** pass a port, e.g. `.\scripts\start_server.ps1 8003` in another terminal. Extra servers share the same `pokemon-showdown/` and don't re-clone or re-install. Start several **one at a time**, waiting for `now listening` before the next
- **Logs per port:** port 8000 keeps its battle logs in `pokemon-showdown/logs/` (which `test_parity.py` reads). Any other port gets `pokemon-showdown/logs/port-<port>/`, so servers side by side don't overwrite each other's `lastbattle.txt` and battle logs. `-PrintLogsDir` (`--print-logs-dir`) prints a port's folder without starting anything; `-SetupOnly` sets up without starting
- **Ports we used:** 8000 for the tests and the demo, 8001 for a temporary second test server, 8002 for PokéChamp, 8003 and up for training and evaluation

## Running the demo

With the server running and the venv active:

```
python scripts/run_demo.py
```

| Flag          | Description                                                                                                 | Default                                                                         |
| ------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `--opponent`  | Bot to play against: `random`, `maxpower` (highest base power move) or `heuristic` (`SimpleHeuristicsPlayer`) | `random`                                                                        |
| `--n-battles` | Number of battles to play                                                                                   | `3`                                                                             |
| `--format`    | Showdown battle format                                                                                      | `gen9randombattle`                                                              |
| `--team`      | Showdown team file, used by **both** players                                                                | `teams/sample_gen9ou.txt` for `gen9ou`, required for other non-random formats   |
| `--verbose`   | Print every decision of the **first** battle                                                                | off                                                                             |
| `--greedy`    | Always pick the most likely legal action instead of sampling                                                | off                                                                             |
| `--checkpoint` | Trained weights to play with, e.g. `models/bc/bc-best/best.pt` or `models/ppo/bcppo-sparse-s0/best.pt`     | random weights                                                                  |
| `--device`    | Where to run the network: `auto`, `cpu` or `cuda`. `auto` uses the GPU if there is one                       | `auto`                                                                          |

Examples:

```
# Gen 9 OU, one battle, per-turn logs, network on the CPU
python scripts/run_demo.py --format gen9ou --n-battles 1 --verbose --device cpu

# The PPO model vs the heuristic bot, one battle with per-turn logs
python scripts/run_demo.py --checkpoint models/ppo/bcppo-sparse-s0/best.pt --opponent heuristic --format gen9ou --verbose --n-battles 1

# Random battles vs the max-power bot, always taking the top action
python scripts/run_demo.py --opponent maxpower --n-battles 5 --greedy
```

To watch battles afterwards, `bc_play.py` saves each one as an HTML replay that opens in a browser (`checkpoints/` is git-ignored; without `--replay-dir` the replays go next to the checkpoint):

```
python scripts/bc_play.py models/ppo/bcppo-sparse-s0/best.pt --opponents heuristic --modes greedy --team-set heldout --n-per-pair 1 --save-replays --replay-dir checkpoints/replays
```

# Behavior Cloning

Trains the network to copy human Gen 9 OU ladder players, from the [PokéChamp dataset](https://huggingface.co/datasets/milkkarten/pokechamp). [docs/BC_PLAN.md](docs/BC_PLAN.md) has the details and results. The committed model `models/bc/bc-best/best.pt` came from these steps, so they are only needed to retrain it. With the venv active (only the last step needs the server):

```
python scripts/bc/download.py --delete-shards          # ~5 min, keeps ~813 MB of gen9ou battles in data/raw/
python scripts/bc/check_replay.py --n 1000             # 0 replay failures expected
python scripts/bc/spot_check.py --verify --n 2000      # every extracted label matches its log
python scripts/bc/build_dataset.py                     # ~5 min on 16 cores, ~390 MB of shards in data/bc/gen9ou/
python scripts/bc_train.py --run my-run                # ~15-20 min on an RTX 5070, checkpoints/bc/my-run/best.pt
python scripts/bc_eval.py checkpoints/bc/my-run/best.pt   # accuracy on val against three baselines
python scripts/bc_play.py checkpoints/bc/my-run/best.pt   # win rates against the three poke-env bots (~2 min)
```

| Step | Expect |
| --- | --- |
| Download | 449,954 / 9,319 / 51,214 battles (train / val / test), 813 MB |
| Replay check | 0 replay failures |
| Label check | 116,758 labels, 0 problems |
| Shards | 11,078,810 / 229,335 / 1,248,221 examples, 7.0% of decisions skipped |

`python scripts/bc_seeds.py --prefix v3-seed --seeds 0 1 2` reproduces bc-best: three seeds, the best picked on val, then scored once on test. Training settings:

| Setting | Value |
| --- | --- |
| Losses | Masked cross-entropy + 0.1 × value MSE (`--value-weight`) |
| Best checkpoint / early stopping | Val **policy** loss, patience 2 (`--select-on`). Total loss rises early because the value head overfits |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, 1% warmup, cosine over 20 epochs, grad clip 1.0 |
| Batch | 1024, bfloat16 on CUDA |

Expect val accuracy about 62% and val policy loss about 0.99. Value MSE above 1.0 means the value head is memorizing outcomes. Options: `--max-train 200000 --epochs 2` (quick check), `--init` (fine-tune), `--min-elo`, `--min-rating`, `--hide-prob`.

- `bc_eval.py` (offline, no server, ~4 s) and `bc_play.py` (online) work on any checkpoint saved with `save_checkpoint`, PPO checkpoints included
- `bc_play.py --save-replays` saves each battle as an HTML replay to open in a browser; `--opponents path/to/other/best.pt` plays two checkpoints head to head; `--team-set heldout` plays the held-out teams
- `bc_eval.py --split test` scores the test split. It was used once, for bc-best's final number (`models/bc/bc-best/eval_test.json`); nothing in PPO or the evaluation uses it

Known data issues (small): 12 of 353K train sides fail with `IndexError on |cant|`; Zoroark/Zorua sides (1.6%) are skipped; 7% of decisions are skipped. The dataset states no license; check before publishing anything trained on it.

# PPO Training

`scripts/ppo_train.py` fine-tunes the network with PPO against a pool of opponents on a local server; `scripts/ppo_seeds.py` trains every recipe x seed. Three recipes, seeds 0, 1 and 2, 15,000 battles each:

| Recipe | Start | Reward |
| --- | --- | --- |
| `bcppo-sparse` | `models/bc/bc-best/best.pt` | +1 win, -1 loss, 0 tie, at the end of the battle |
| `bcppo-shaped` | `models/bc/bc-best/best.pt` | Sparse plus potential-based shaping on HP and Pokémon left |
| `scratch-sparse` | Random weights | Sparse |

Runs are named `<recipe>-s<seed>` and write to `checkpoints/ppo/<run>/`: `config.json`, `log.csv` (one row per iteration), `last.pt` (the resume point), `iter_XXXX.pt` every 10 iterations and `best.pt`, the **final** weights (no selection). A finished run also copies `config.json` and `log.csv` to `results/runs/<run>/`.

The 9 runs used these exact commands, three windows at once, one server each (8003, 8004, 8005), shown here for seed 0:

```
python scripts/ppo_train.py --run bcppo-sparse-s0 --init models/bc/bc-best/best.pt --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume
python scripts/ppo_train.py --run bcppo-shaped-s0 --init models/bc/bc-best/best.pt --reward shaped --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume
python scripts/ppo_train.py --run scratch-sparse-s0 --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume
```

`ppo_seeds.py` runs the same commands for every recipe and seed, skips finished runs, resumes unfinished ones and refuses a run whose saved config differs (other budget, reward or opponents). With servers on 8003 and 8004:

```
python scripts/ppo_seeds.py --parallel 2 --base-port 8003
python scripts/ppo_seeds.py --check-only        # print the plan and check the saved configs, train nothing
```

Each run took 0.71-0.85 h (about 42-51 minutes) on the laptop's CPU with three running at once ([results/RESULTS.md](results/RESULTS.md) section 4). `--resume` continues from `last.pt` after Ctrl+C, a crash or a reboot; a finished run prints `already finished` and exits 0.

How to read a training line (`log.csv` has the same numbers and more):

```
it 2/59 | 256 battles 13094 dec | win heuristic 54% maxpower 88% random 100% bc 49% | pi -0.0108 v 0.1022 ent 1.201 kl_bc 0.0014 ev 0.46 | drop 0 | 4.48 b/s | ETA 0.9h
```

- `win ...` are this iteration's win rates against each pool opponent (sampled play, noisy: about ±8 points)
- `pi`, `v`, `ent` are the policy loss, value loss and entropy; `kl_bc` is the KL from the frozen BC policy; `ev` is the critic's explained variance
- BC + PPO runs say `(critic only)` for their first 5 iterations, where `pi` and `kl_bc` are 0
- Warning signs: repeated `TIMEOUT`, `drop` above about 25 every iteration, under 2 battles/s, or `ent` below 0.3. A NaN stops the run by itself and saves `debug_batch.pt`

## PPO Design

| Setting | Value |
| --- | --- |
| Network | The BC network unchanged: `PolicyValueNet`, 2,831,508 parameters, 14 masked policy logits and a tanh value head |
| Illegal actions | Logit -inf; log-probs, entropy and KL are taken over legal actions only |
| Iteration | 256 battles (16 at once) with a CPU copy of the network, then one update; 59 iterations per run |
| Opponent pool | heuristic 0.4, max power 0.2, random 0.1, frozen BC 0.3, on the 8 train teams |
| PPO | clip 0.2, 4 epochs, minibatch 1024 decisions, gamma 0.99, GAE lambda 0.95, value coef 0.5, entropy coef 0.01, grad clip 0.5, AdamW (no weight decay) |
| Learning rate | 1e-5 from BC, 3e-4 from scratch |
| KL to BC | Penalty 0.1 decaying linearly to 0.02 (from BC); 0 from scratch, where it is only logged |
| Critic warm-up | From BC, the first 5 iterations (1,280 battles, counted in the budget) train only the value head at lr 3e-3, since the BC value head is weak (it picks the winner 69% of the time) |
| Value scale | Targets divided by 1.5 and critic outputs multiplied by 1.5 in every run, so shaped returns (within ±1.5) fit the tanh head and all runs stay comparable |
| Shaped reward | r' = r + gamma Phi(s') - Phi(s), Phi = 0.25 × (our mean HP fraction - theirs) + 0.25 × (our Pokémon left - theirs) / 6, so |Phi| <= 0.5 (Ng et al., 1999: the optimal policy is unchanged) |
| Seeds | Python, numpy and torch are seeded, but Showdown's battle RNG can't be, so runs aren't bit-for-bit reproducible; hence 3 seeds per recipe |

# Evaluation

`scripts/eval_matrix.py` plays every agent (BC and every finished run in `checkpoints/ppo`) against random, max power and heuristic, on the 4 held-out teams and the 8 train teams, greedy and sampled. Then it plays an Elo round robin and the decision-cost cells, writes one JSON per cell to the evaluation folder and rebuilds `results/RESULTS.md`.

| Cell | Battles | What |
| --- | --- | --- |
| Matrix | 400 (held-out: 25 per team pair) or 448 (train: 7 per pair) | Each agent vs each bot, team set and mode |
| Elo | 208 (13 per held-out team pair) | Bot vs bot, and BC vs seed 0 of each recipe, sampled; agent-vs-bot Elo games come from the held-out matrix cells |
| Cost | 64, one at a time | BC's ms per decision vs random, one cell per `--cost-devices` device (default `cpu`; we re-measured `cpu cuda` with `--cost-only`) |

That is 130 cells and 52,816 battles for BC plus 9 runs, about 40 minutes on two servers. A cell that fails or runs over 60 minutes writes nothing and is retried on the next run, and finished cells are skipped, so rerunning the same command carries on.

```
# Start servers on 8003 and 8004 first (one at a time), then:
python scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-13 --parallel 2 --base-port 8003

# Rebuild RESULTS.md, elo.json and cost.json from the saved cells and the PokéChamp JSONL, playing nothing
python scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-13 --report-only

# Clean cost numbers: with nothing else running and only 8003 up, re-measure ms per decision on CPU and CUDA
python scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/2026-12-13 --cost-only --cost-devices cpu cuda --base-port 8003
```

The cost cells record whether PokéChamp's server (port 8002) was up while they ran; if so, RESULTS.md marks the cost section **Provisional** until `--cost-only` re-measures it. Each worker's full output goes to `<out>/logs/worker-<port>.log` (git-ignored).

`scripts/overnight.py` runs the whole night unattended, in a standalone window: it checks the runs' configs, starts its own servers on 8003 and 8004 one at a time (restarting any that dies), calibrates speed for about 3 minutes, writes a plan, trains whatever is left with `ppo_seeds.py` (no run starts once it can't finish with the evaluation before `--until`), runs `eval_matrix.py`, copies the runs to `results/runs/` and prints the git commands. It keeps Windows awake and logs to `results/overnight/` (git-ignored). Rerunning it skips finished runs and cells.

```
python scripts/overnight.py --parallel 2 --base-port 8003 --until 07:00
python scripts/overnight.py --dry-run           # stop after the plan
```

`python scripts/make_figures.py` then redraws the figures in `results/figures/` from the committed results (no server).

# PokéChamp

[scripts/pokechamp/README.md](scripts/pokechamp/README.md) has the setup (uv, PokéChamp at commit `f5c359e`, Ollama with `llama3.1:8b`) and the details. PokéChamp runs as shipped (minimax, optimized "Fast" path, K=2, temperature 0.3) with one bug fix (a `NameError` that threw away every finished search); its LLM runs locally in Ollama, so no paid APIs. Our side plays greedy on the held-out teams, one battle at a time, and forfeits a battle still running after 45 minutes (`timeout`, left out of the win rate). With a server on 8002:

```
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\bc\bc-best\best.pt -AgentName bc -N 100 -Until 21:30
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\ppo\bcppo-sparse-s0\best.pt -AgentName bcppo-sparse-s0 -N 100 -Until 10:00
```

It appends one line per battle to `results/pokechamp/<agent>.jsonl` and resumes from the line count. PokéChamp's thinking alone took a median 21.5 minutes per battle on the laptop and 12.0 on the RTX 5070 (`results/pokechamp/serve/`), so we played 59 battles against bc and 69 against bcppo-sparse-s0 (not the 100 aimed for). bcppo-sparse-s0 was chosen before any results were in.

The two agents were played on two machines (the `gpu` field of each JSONL line): bc on Kazi's laptop (RTX 5060 Laptop GPU), bcppo-sparse-s0 on Andy's machine (RTX 5070). Both win rates are valid: same PokéChamp model, settings and commit `f5c359e`, and our side's network is the same either way. The cost comparison uses only the laptop's battles, since PokéChamp's latency depends on the GPU (45.7 s per decision on the laptop, 28.2 s on the RTX 5070).

# Results

Everything is in [results/RESULTS.md](results/RESULTS.md) (generated from `results/2026-12-13/`), and the figures in [results/figures/](results/figures/). Win rates are on the 4 held-out teams, greedy, with 95% Wilson intervals; PPO recipes pool their 3 seeds (1,200 battles):

| Agent | Random | Max base power | Heuristic | PokéChamp |
| --- | --- | --- | --- | --- |
| PPO from scratch | 91.8% [90.1, 93.2] | 47.7% [44.9, 50.5] | 17.8% [15.8, 20.1] | not run |
| BC only | 99.8% [98.6, 100.0] | 93.2% [90.4, 95.3] | 79.5% [75.3, 83.2] | 83.1% [71.5, 90.5], n=59 |
| BC + PPO sparse | 99.8% [99.4, 100.0] | 95.2% [93.8, 96.2] | 81.2% [78.9, 83.3] | 91.3% [82.3, 96.0], n=69 (s0 only) |
| BC + PPO shaped | 99.8% [99.4, 100.0] | 94.8% [93.3, 95.9] | 81.2% [78.9, 83.4] | not run |

How to read it:

- **BC + PPO vs PPO from scratch:** at the same 15,000 battles, starting from BC wins by a wide margin against every bot (e.g. 81% vs 18% against the heuristic bot). From scratch is still climbing at the end ([training_heuristic.png](results/figures/training_heuristic.png))
- **BC + PPO vs BC alone:** clear in sampled play (heuristic: 67.1% sparse and 69.7% shaped vs 52.2%, intervals apart) and in the sampled head to head (bcppo-sparse-s0 beat BC 136 of 208). In greedy play on held-out teams the intervals overlap (81.2% vs 79.5%), so that difference is inconclusive
- **Sparse vs shaped:** no difference we can measure; every held-out interval overlaps and the training curves lie on top of each other ([sparse_vs_shaped.png](results/figures/sparse_vs_shaped.png))
- **Generalization:** every recipe wins less on held-out teams than on train teams against max power and heuristic (BC + PPO sparse, heuristic, greedy: 95.2% train vs 81.2% held-out). BC alone shows a similar gap (90.6% vs 79.5%), so part of it is the held-out teams being harder, not only PPO overfitting ([generalization.png](results/figures/generalization.png)). Section 7 of RESULTS.md has every gap with its intervals, the held-out win rate per team (greedy against the heuristic bot, bulky setup is our best team and hazard stack our worst for every recipe) and a leave-one-team-out check: leaving out any one held-out team never reverses BC + PPO's lead over PPO from scratch, nor its sampled-play lead over BC against max power and heuristic. The greedy difference from BC is small enough that one leave-out flips it (sparse, heuristic: -0.1 points without our sticky webs), as inconclusive as the pooled number
- **Elo** (Bradley-Terry, Random = 1000): bcppo-sparse-s0 greedy 1966 [1917, 2022], bc greedy 1925 [1874, 1977], heuristic 1704, PokéChamp 1617 [1500, 1709] from its 128 games ([elo.png](results/figures/elo.png))
- **Cost on the same laptop:** our network takes 1.64 ms per decision on the CPU and 2.72 ms on CUDA; PokéChamp took 45.7 s, about 20,845x ours in the same battles ([cost.png](results/figures/cost.png)). Each PPO run took 0.71-0.85 h of CPU wall-clock on the laptop

# Deviations From Our Slides

- **14 actions, not 13:** 4 moves, 4 moves + Terastallize and 6 switches (one per team slot, the active Pokémon's masked)
- **Features:** no action history and no speed comparison; the observation has all 12 Pokémon (ours and theirs) concatenated, 4 move slots and field numbers (553 values)
- **Network trunk:** 1024 -> 512 -> 256
- **Training cost** is CPU wall-clock hours on the laptop, not GPU-hours: PPO's update runs on the CPU (the network is small and rollouts are CPU-bound)
- **PokéChamp** played only bc and bcppo-sparse-s0, not the scratch or shaped runs, and for 59 and 69 battles, not 100. It ran its optimized "Fast" minimax path as shipped, which its paper reports as weaker than its standard `tree_search`
- **PokéChamp machines:** bcppo-sparse-s0's games ran on a second machine (RTX 5070), so only bc's games enter the cost comparison

# Example Output

From an actual run of `python scripts/run_demo.py --format gen9ou --n-battles 1 --verbose --device cpu` (turn 1, then the summary):

```
PokeBot vs random, 1 battle(s) of gen9ou
Team: C:\Users\Kazi\Desktop\PokeBot\teams\sample_gen9ou.txt
Network on: cpu
--- Turn 1 ---
Observation:  553 values in 5 arrays
Legal mask:   [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
Top actions:
   6    9.9%  Spikes + Tera
   0    9.8%  Earthquake
   5    8.9%  Protect + Tera
Value:        -0.191
Chosen:       6    9.9%  Spikes + Tera  (sampled)
Decision:     3.9 ms
...

=== Summary ===
Wins:              0/1
Win rate:          0.0%
Average turns:     170.0
Avg ms / decision: 0.49 (175 decisions)
```

How to read it:

- Actions are numbered 0–13: 0–3 use a move, 4–7 use a move and Terastallize, 8–13 switch to one of the 6 team slots
- Moves are sorted by move id and the team by species, so an action always means the same move or Pokémon. Above, Gliscor is out and its switch action (11) is masked
- `Value` is the network's guess at who's winning, from -1 to +1. With random weights it doesn't mean anything yet
- On the GPU the first decision takes ~150 ms (one-time setup) and pulls up the average in short runs

With `--checkpoint models/ppo/bcppo-sparse-s0/best.pt --opponent heuristic`, the same command won its battle in 23 turns, and turn 1 put 35% on switching to Gliscor with a value of +0.34.

# Tests

Start the server first. `check_env.py` is the only one that doesn't need it.

`scripts/check_all.py` runs them all (plus the checks listed below) and prints a PASS / FAIL / SKIP table. Run it before committing:

```
.venv\Scripts\python.exe scripts/check_all.py            # everything (~10 min, needs the server on 8000)
.venv\Scripts\python.exe scripts/check_all.py --quick    # 20 parity battles instead of 100, only the BC PPO smoke run
.venv\Scripts\python.exe scripts/check_all.py --cpu-only # hide the GPU, e.g. while PokéChamp uses it; cuda parts skip
.venv\Scripts\python.exe scripts/check_all.py --offline  # no server needed
.venv\Scripts\python.exe scripts/check_all.py --list     # what each check does; --only NAME... runs a few
```

The dataset checks (`replay`, `labels`) only run when `data/raw/gen9ou/` exists. Results go to `results/checks/last.json` (git-ignored).

| Script                    | What it checks                                                                                                       | Command                          |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| `scripts/check_env.py`    | Python, poke-env, torch and numpy versions, whether torch sees a GPU, and that a small tensor op works               | `python scripts/check_env.py`    |
| `scripts/smoke_test.py`   | The server and poke-env work: one `gen9randombattle` between `RandomPlayer` and `MaxBasePowerPlayer`, prints the winner and turn count | `python scripts/smoke_test.py`   |
| `scripts/test_actions.py` | Action mask, action-to-order mapping and slot orders: 3 `gen9ou` battles with the sample team, random legal actions, every order checked, fails if Showdown rejects one or a slot moves. `--format gen9randombattle` tests random battles | `python scripts/test_actions.py` |
| `scripts/test_parity.py`  | Live and replayed encodings match: 20 `gen9ou` battles, each replayed from the server's log the way the dataset's logs are, compared feature by feature every turn | `python scripts/test_parity.py` |
| `scripts/bc/check_replay.py` | Dataset logs replay through poke-env (no server needed): failures by reason | `python scripts/bc/check_replay.py --n 1000` |
| `scripts/bc/spot_check.py` | Every extracted training label matches the log (no server needed) | `python scripts/bc/spot_check.py --verify --n 2000` |
| `scripts/test_ppo.py`     | `--offline`: masked math, GAE, critic warm-up, resume, shaped reward and a golden PPO update (CPU and CUDA). `--online`: 2-iteration runs from BC and scratch. `--shaped`: Phi bounds on real states and a short shaped run | `python scripts/test_ppo.py --offline` |

`check_all.py` also checks, without a script of their own:

| Check | What it checks |
| --- | --- |
| `bc_loads` | `models/bc/bc-best/best.pt` loads: encoder v3, 2,831,508 parameters |
| `gitignore` | Results, figures and `models/ppo/` are committed; data, checkpoints, the server and generated logs stay ignored |
| `teams` | Every team in `teams/splits.json` passes the pinned server's validator, 6 Pokémon with 4 moves each |
| `server_ports_isolated` | Servers on 8000, 8003 and 8004 keep separate `lastbattle.txt`, battle logs and REPL sockets |
| `pokechamp_loader` | The PokéChamp loader on a fixture: counts, timeouts and errors left out of the win rate, Wilson interval |
| `eval_report_only` | `eval_matrix.py --report-only` on a saved quick evaluation: no battles, PokéChamp merged in |
| `ppo_seeds_config` | `ppo_seeds.py --check-only` skips a finished run and refuses one with another budget |
| `overnight_dry` | `overnight.py --dry-run`: a plan for 9 runs that fits 07:00 and leaves runs out at 01:00 |
| `figures` | `make_figures.py` redraws all 8 figures from the committed results |
| `bc_strength`, `heldout_smoke` | BC wins at least 12 of 16 greedy battles vs the heuristic bot, and vs random on the held-out teams |
| `ppo_smoke`, `ppo_shaped_smoke` | Short live PPO runs (`test_ppo.py --online`, `--shaped`) |
| `eval_quick` | `eval_matrix.py --quick` with BC and two fake runs: every cell played, RESULTS.md filled |

`test_actions.py` ends with `All chosen actions mapped to legal orders.` when it passes.

# Teams

- **Default team:** `--format gen9ou` uses `teams/sample_gen9ou.txt` (Gliscor, Darkrai, Dragonite, Gholdengo, Ting-Lu, Zamazenta) for both players
- **Train and held-out teams:** `teams/splits.json` lists 8 train teams (balance, bulky offense, sample, weather/screens, hyper offense, stall, sand, volt-turn), which PPO trains on, and 4 held-out teams (sun, hazard stack, bulky setup, sticky webs), which only the evaluation and PokéChamp use. Every team passes the pinned server's validator (`check_all.py --only teams`)
- **Your own team:** export it from the Showdown teambuilder, save it as a text file and pass `--team path/to/team.txt`. Both players use it. `Gender: M` lines are fine; the demo converts them for poke-env. To check one: `node pokemon-showdown validate-team gen9ou < team.txt` in `pokemon-showdown/`
- **Rejected teams:** if the server rejects the team (illegal move, banned Pokémon, etc.), the demo stops with `Error: the server rejected the team.` followed by the server's reasons, and exits with code 1

# Troubleshooting

| Problem                                                                                  | Fix                                                                                                                                                                   |
| ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A script prints `ConnectionRefusedError` (`[WinError 1225]` on Windows) and then hangs   | The server isn't running. Ctrl+C, start it in another terminal, wait for `Worker 1 now listening on 0.0.0.0:8000` and try again                                       |
| The server crashes with `EADDRINUSE ... 8000`                                            | Another server already has port 8000, often one still open in another terminal. Use that one or stop it first                                                         |
| PowerShell says "running scripts is disabled on this system"                             | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then open a new terminal                                                                              |
| `python` opens the Microsoft Store or says "Python was not found" (Windows)              | Create the venv with `py -m venv .venv`. Once the venv is active, `python` works                                                                                      |
| `pip install` fails with `No such file or directory ... torch\include\...` and a Long Path hint | The repo's folder path is too long for torch's files. Clone it somewhere shorter (e.g. `C:\Users\<you>\PokeBot`) or enable Windows long paths                   |
| `check_env.py` says `GPU: no` on an NVIDIA machine                                       | That's the CPU build of torch. See setup step 6                                                                                                                       |
| `import torch` fails with `No module named 'torch.torch_version'`, or the server crashes with `spawn EFTYPE` / `Cannot find module` | An install was cut off partway, often by OneDrive syncing the folder during it. Reinstall (torch: setup step 6; server: delete `pokemon-showdown/node_modules` and run `npm ci` there), and keep the repo outside OneDrive |
| `--device cuda` gives "torch can't see a GPU"                                            | Same as above, or there's no NVIDIA GPU. Use `--device cpu` or `auto`                                                                                                 |
| `Error: the server rejected the team.`                                                   | Fix the lines in the team file that the reasons below the error point to                                                                                              |
| A battle crashed mid-run                                                                 | Just run the script again. Every run logs in with new usernames (e.g. `PokeBot-a83b`), so a leftover battle can't block it. The old battle stays open on the server until it restarts |
| Encoder version mismatch when loading a checkpoint                                       | Checkpoints only load under their encoder version (now 3). Check out the matching code, or rebuild the shards and retrain                                             |
| No output while training through a pipe                                                  | Set `PYTHONUNBUFFERED=1`                                                                                                                                              |
| Out of memory loading the BC shards                                                      | `--max-train` or `--min-elo 1600`                                                                                                                                     |
| `CRASH: ... ENOENT ... rename 'lastbattle.txt.NEW'` with several servers                 | Servers started before per-port logs shared `logs/`. Restart them with `start_server.ps1 <port>`; each then prints its own `Logs: ...\logs\port-<port>`. One `CRASH` line about `spotlights.json` around midnight or `seasons.json` on the hour is harmless |
| A long run's window freezes and its title starts with "Select"                           | A click started a text selection, which pauses the program the next time it prints. Press Esc                                                                         |
| PPO says `No Showdown server on localhost:<port>`                                        | Start that port's server, then rerun the same command with `--resume`                                                                                                 |

# Specs

The demo runs in [Example Output](#example-output) were done on a Windows 11 Pro desktop with an Intel Core i7-14700K CPU, 32 GB of RAM and an RTX 4070 GPU. BC was trained on an RTX 5070. PPO training, the evaluation, the cost numbers and PokéChamp's games against bc ran on a Windows 11 laptop with an Intel Core i7-13620H (10 cores, 16 threads), 32 GB of RAM and an RTX 5060 Laptop GPU; PokéChamp's games against bcppo-sparse-s0 ran on a machine with an RTX 5070.

# Team

Kazi Mansha and Andy Chen
