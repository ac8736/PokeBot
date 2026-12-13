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
| `pokebot/teams.py`         | `load_team()` for Showdown team files, and the default team per format                            |
| `pokebot/player.py`        | `PokeBotPlayer`, a poke-env `Player` driven by the network, with verbose logs and decision timing |
| `scripts/run_demo.py`      | The demo: PokeBot vs one of poke-env's bots, with a summary at the end                            |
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
| `scripts/bc_eval.py`       | Offline evaluation: action accuracy and value metrics of checkpoints against three baselines      |
| `scripts/bc_play.py`       | Online evaluation: win rates against poke-env's bots or another checkpoint; can save HTML replays |
| `docs/BC_PLAN.md`          | Plan for behavior cloning, with status and results                                                |
| `docs/HANDOFF.md`          | Handoff guide: clean-machine setup, data, training, evaluation, and a starting plan for PPO       |
| `docs/RUNBOOK.md`          | Step-by-step commands for the long jobs (training, full evaluations) and what to push afterwards  |
| `models/bc/bc-best/`       | The behavior cloning model (`best.pt`, encoder v3) with its config, training log and test results |
| `scripts/start_server.ps1` | Sets up and starts the local Showdown server (Windows PowerShell)                                 |
| `scripts/start_server.sh`  | Sets up and starts the local Showdown server (Mac/Linux)                                          |
| `teams/sample_gen9ou.txt`  | Default Gen 9 OU team                                                                             |
| `teams/weather_screens_gen9ou.txt` | Second OU team (rain, sand, terrain, screens), used by the parity test                   |
| `teams/bulky_offense_gen9ou.txt` | Third OU team (Great Tusk, Iron Valiant, Raging Bolt, ...), used by `bc_play.py`           |
| `teams/balance_gen9ou.txt` | Fourth OU team (Toxapex, Garganacl, Blissey, Dondozo, ...), used by `bc_play.py`                   |
| `pokemon-showdown/`        | Local Showdown server, cloned by the start script on first run (not committed)                    |
| `SETUP.md`                 | Longer setup walkthrough                                                                          |
| `requirements.txt`         | Python dependencies                                                                               |

# Overview

PokeBot is a reinforcement learning agent for Pokémon Showdown's Gen 9 OU format, built on [poke-env](https://github.com/hsahovic/poke-env) and playing against a local Showdown server. The full project will train a policy/value network with behavior cloning and then PPO.

**Note:** Without `--checkpoint` the demo uses an **untrained network with random weights**, which runs the whole pipeline end to end but doesn't play well. A behavior cloning checkpoint (trained on human Gen 9 OU ladder games, see [docs/BC_PLAN.md](docs/BC_PLAN.md)) picks the human's action 62.6% of the time on held-out games and beats `SimpleHeuristicsPlayer` about 95% of the time in greedy play. That model is committed at `models/bc/bc-best/best.pt` ([its README](models/bc/bc-best/README.md) has the full results); other checkpoints go in the git-ignored `checkpoints/`.

# Instructions

## Requirements

- Python 3.10+ (behavior cloning tested on 3.14; the demo also on 3.12)
- Node.js, which runs the Showdown server (tested on v22). Check with `node --version`
- Git

## Setup

Run everything from the repo root. [SETUP.md](SETUP.md) has a longer walkthrough.

1. Clone the repo (`main` is the default branch)
   ```
   git clone https://github.com/ac8736/PokeBot.git
   cd PokeBot
   ```
2. (Windows only) Allow PowerShell to run local scripts. Only needed once
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
3. Create and activate the virtual environment. Activate it again in every new terminal; your prompt should start with `(.venv)`
   1. Windows: `py -m venv .venv` then `.venv\Scripts\Activate.ps1`
   2. Mac/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install the Python packages
   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. Check the environment with `python scripts/check_env.py`. It should print the Python, poke-env, torch and numpy versions and whether torch can see a GPU
6. (Optional, NVIDIA GPU, Windows) On Windows `requirements.txt` installs the CPU build of torch; on Linux PyPI's torch is already the CUDA build, so skip this step there. For the GPU build on Windows, run the line below (CUDA 13.2 build, tested on an RTX 5070 with driver 610.88; see [pytorch.org](https://pytorch.org/get-started/locally/) for other versions). `--force-reinstall` matters: without it pip keeps the CPU build, since the version number is the same
   ```
   python -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
   ```

## Starting the server

Start the server in a second terminal, since it keeps running:

- Windows: `.\scripts\start_server.ps1`
- Mac/Linux: `bash scripts/start_server.sh`

The first start clones `smogon/pokemon-showdown` into `pokemon-showdown/`, checks out the pinned commit, runs `npm install` and creates `config/config.js`, so it takes a few minutes. Later starts go straight to the server. It's ready when it prints `Worker 1 now listening on 0.0.0.0:8000`. Battles can be watched at <http://localhost:8000>, and Ctrl+C stops the server. The script also turns on battle logs (`pokemon-showdown/logs/`), which `test_parity.py` needs.

- **Pinned version:** both scripts keep the server at Showdown commit `e5d26285a` (`$ShowdownCommit` in `start_server.ps1`, `SHOWDOWN_COMMIT` in `start_server.sh`; change both together), so every machine plays by the same rules. An existing `pokemon-showdown/` is moved to that commit (fetching it if needed), and `npm install` reruns only when `package-lock.json` changed (and once on an install made before the pin)
- **More servers:** pass a port, e.g. `.\scripts\start_server.ps1 8001` in another terminal. Extra servers share the same `pokemon-showdown/` and don't re-clone or re-install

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
| `--checkpoint` | Trained weights to play with, e.g. `models/bc/bc-best/best.pt`                                            | random weights                                                                  |
| `--device`    | Where to run the network: `auto`, `cpu` or `cuda`. `auto` uses the GPU if there is one                       | `auto`                                                                          |

Examples:

```
# Gen 9 OU, one battle, per-turn logs, network on the CPU
python scripts/run_demo.py --format gen9ou --n-battles 1 --verbose --device cpu

# Gen 9 OU vs the heuristic bot
python scripts/run_demo.py --format gen9ou --opponent heuristic --n-battles 1 --verbose

# Random battles vs the max-power bot, always taking the top action
python scripts/run_demo.py --opponent maxpower --n-battles 5 --greedy
```

# Behavior Cloning

Trains the network to copy human Gen 9 OU ladder players, from the [PokéChamp dataset](https://huggingface.co/datasets/milkkarten/pokechamp). [docs/BC_PLAN.md](docs/BC_PLAN.md) has the details and results. With the venv active (only the last step needs the server):

```
python scripts/bc/download.py --delete-shards          # ~5 min, keeps ~813 MB of gen9ou battles in data/raw/
python scripts/bc/build_dataset.py                     # ~5 min on 16 cores, ~390 MB of shards in data/bc/gen9ou/
python scripts/bc_train.py --run my-run                # ~15-20 min on an RTX 5070, checkpoints/bc/my-run/best.pt
python scripts/bc_eval.py checkpoints/bc/my-run/best.pt   # accuracy on val against three baselines
python scripts/bc_play.py checkpoints/bc/my-run/best.pt   # win rates against the three poke-env bots (~2 min)
```

- `bc_play.py --save-replays` saves each battle as an HTML replay to open in a browser; `--opponents path/to/other/best.pt` plays two checkpoints head to head
- `bc_eval.py --split test` scores the test split. Use it once, for the final number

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

# Tests

Start the server first. `check_env.py` is the only one that doesn't need it.

`scripts/check_all.py` runs them all (plus a load check of the BC model, a `.gitignore` check and a short BC strength test) and prints a PASS / FAIL / SKIP table. Run it before committing:

```
.venv\Scripts\python.exe scripts/check_all.py            # everything (~2 min, needs the server)
.venv\Scripts\python.exe scripts/check_all.py --quick    # 20 parity battles instead of 100
.venv\Scripts\python.exe scripts/check_all.py --offline  # no server needed
.venv\Scripts\python.exe scripts/check_all.py --list     # what each check does; --only NAME... runs a few
```

The dataset checks (`check_replay.py`, `spot_check.py`) only run when `data/raw/gen9ou/` exists. Results go to `results/checks/last.json`.

| Script                    | What it checks                                                                                                       | Command                          |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| `scripts/check_env.py`    | Python, poke-env, torch and numpy versions, whether torch sees a GPU, and that a small tensor op works               | `python scripts/check_env.py`    |
| `scripts/smoke_test.py`   | The server and poke-env work: one `gen9randombattle` between `RandomPlayer` and `MaxBasePowerPlayer`, prints the winner and turn count | `python scripts/smoke_test.py`   |
| `scripts/test_actions.py` | Action mask, action-to-order mapping and slot orders: 3 `gen9ou` battles with the sample team, random legal actions, every order checked, fails if Showdown rejects one or a slot moves. `--format gen9randombattle` tests random battles | `python scripts/test_actions.py` |
| `scripts/test_parity.py`  | Live and replayed encodings match: 20 `gen9ou` battles, each replayed from the server's log the way the dataset's logs are, compared feature by feature every turn | `python scripts/test_parity.py` |
| `scripts/bc/check_replay.py` | Dataset logs replay through poke-env (no server needed): failures by reason | `python scripts/bc/check_replay.py --n 1000` |
| `scripts/bc/spot_check.py` | Every extracted training label matches the log (no server needed) | `python scripts/bc/spot_check.py --verify --n 2000` |

`test_actions.py` ends with `All chosen actions mapped to legal orders.` when it passes.

# Teams

- **Default team:** `--format gen9ou` uses `teams/sample_gen9ou.txt` (Gliscor, Darkrai, Dragonite, Gholdengo, Ting-Lu, Zamazenta) for both players
- **Your own team:** export it from the Showdown teambuilder, save it as a text file and pass `--team path/to/team.txt`. Both players use it. `Gender: M` lines are fine; the demo converts them for poke-env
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

# Specs

The demo runs were done on a Windows 11 Pro desktop with an Intel Core i7-14700K CPU, 32 GB of RAM and an RTX 4070 GPU.

# Team

Kazi Mansha and Andy Chen
