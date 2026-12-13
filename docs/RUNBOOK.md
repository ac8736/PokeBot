# PokeBot Runbook

Kazi's command list for everything that runs outside a Claude Code session (long training, overnight evaluation), newest entry last. Each entry says which commit it needs, what to run, how long it takes, what success looks like, and what (if anything) to commit.

Conventions for every entry:

- Run commands in **Windows PowerShell from the repo root** (`C:\Users\mmans\Desktop\PokeBot`), one line at a time. The venv doesn't need activating: every command calls `.venv\Scripts\python.exe` directly.
- **Long jobs run in standalone PowerShell windows** (Start menu > "Windows PowerShell", then `cd C:\Users\mmans\Desktop\PokeBot`), never in VS Code terminals, so closing VS Code can't kill them. "Window S1", "Window T1", ... are such windows. Leave server windows open for the whole job.
- **Ports:** 8000 = Claude Code sessions and `check_all.py`; 8001 = a temporary second server for tests; 8002 = PokéChamp only; 8003+ = training and evaluation. Only you start or stop servers on 8000 and 8002.
- Commit only where an entry says so (results under `results/` or `models/ppo/`). Setup, check and smoke entries commit nothing.
- **Checks and the GPU:** run `check_all.py` with `--cpu-only` whenever PokéChamp is running on this laptop; run it without the flag (full GPU coverage) once PokéChamp is stopped.

---

## 1. Machine setup and first check (2026-12-12)

**Commit:** branch `ppo`, "Add check_all.py and RUNBOOK; pin Showdown" or later.
**Runtime:** about 15-25 minutes the first time (mostly downloads), then about 2 minutes for the checks. Already done on the laptop; repeat only on a fresh clone or a new venv.
**Commit afterwards:** nothing.

### 1.1 Prerequisites

Git, Python (3.10+, tested on 3.14) and Node.js (tested on v22 and v24). Each command should print a version:

```powershell
git --version
py --version
node --version
```

Keep the repo outside OneDrive or any synced folder.

### 1.2 Python environment

Once per machine, allow PowerShell to run local scripts (needed for the server script):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Create the venv (skip the first line if `.venv` already exists) and install the packages:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional, for `--device cuda` and the CUDA golden check: the CUDA build of torch. `nvidia-smi` must report "CUDA Version" 13.2 or higher (update the driver otherwise). `--force-reinstall` matters, or pip keeps the CPU build:

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python.exe scripts/check_env.py
```

`check_env.py` prints the versions and `GPU: yes (...)` or `GPU: no (running on CPU)`. Both are fine: PPO's update runs on the CPU by default.

### 1.3 Power settings for overnight runs

Plugged in, no sleep or hibernation on AC power, lid close does nothing:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```

Also set Settings > System > Power & battery > Power mode to **Best performance**, and pause Windows Update (Settings > Windows Update > Pause updates) before any overnight run. To restore normal sleep later: `powercfg /change standby-timeout-ac 30`.

### 1.4 Start the session server (port 8000)

In its own window:

```powershell
.\scripts\start_server.ps1
```

The first time it clones Showdown, checks out the pinned commit `e5d26285a`, runs `npm install` and creates its config (a few minutes). It's ready when it prints `Worker 1 now listening on 0.0.0.0:8000`.

### 1.5 Run the checks

```powershell
.venv\Scripts\python.exe scripts/check_all.py
if ($LASTEXITCODE -eq 0) { "ALL CHECKS PASSED" } else { "CHECKS FAILED: see the table above" }
```

**Success:** every check is `PASS` except `replay` and `labels`, which are `SKIP` (`no data/raw/gen9ou`) unless the dataset is present. If it prints `No Showdown server on localhost:8000`, wait for `Worker 1 now listening` in 1.4 and rerun.

### 1.6 If interrupted

Everything here can be rerun safely. The server script picks up where it left off (no re-clone; `npm install` only reruns if it didn't finish). If a pip install was cut off, rerun its line. If `import torch` then fails with `No module named 'torch.torch_version'`, rerun the CUDA line (or `.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.15.0`).

### 1.7 Afterwards

**Commit nothing.** `results\checks\last.json` is git-ignored on purpose.

---

## 2. Held-out teams: re-run the checks (2026-12-12)

**Commit:** branch `ppo`, "Add held-out Gen 9 OU teams and train/held-out split" or later.
**Runtime:** about 2-3 minutes.
**Commit afterwards:** nothing.

This added 8 teams (`teams/*_gen9ou.txt`), the split `teams/splits.json` (8 train teams, 4 held-out), `--team-set {train,heldout,all}` in `scripts/bc_play.py`, and two checks: `teams` (every team passes the pinned server's validator, run through Node) and `heldout_smoke` (BC plays the held-out teams against the random bot).

### 2.1 Server

The session server on port 8000 (1.4).

### 2.2 Run the checks

```powershell
.venv\Scripts\python.exe scripts/check_all.py
if ($LASTEXITCODE -eq 0) { "ALL CHECKS PASSED" } else { "CHECKS FAILED: see the table above" }
```

**Success:** `teams` is `PASS` with the note `12 teams valid for gen9ou, 6 Pokemon with 4 moves each`, and `heldout_smoke` is `PASS` with about `16/16 wins on held-out teams` (it needs at least 12).

If `teams` fails with `node is not on PATH`, install Node.js and open a new window. If it says a team is `INVALID`, `pokemon-showdown` isn't on the pinned commit: stop the 8000 server, rerun `.\scripts\start_server.ps1` once (it moves it there).

### 2.3 If interrupted

Rerun 2.2; nothing is written except `results\checks\last.json`.

### 2.4 Afterwards

**Commit nothing.**

---

## 3. Tonight: sparse runs (2026-12-12) — SUPERSEDED by entry 4

**Superseded: don't run this entry.** No training had started; entry 4 runs all 9 runs (sparse and shaped) tonight instead. Kept for the record.

**Commit:** branch `ppo` with this session's changes (critic warm-up lr, the PPO review fixes, the laptop-only workflow), or later.
**Runtime:** about 10 minutes of setup and the Ctrl+C test, then about **2-2.5 hours** for the two back-to-back runs in each window (plan for up to 3.5 h). Measured on this laptop at 256 battles per iteration: one run alone plays about 6.9 battles/s, two at once about 5.4 battles/s each. Three at once should be about 4.5 battles/s each, so **about 55-65 minutes per 15,000-battle run**. Every iteration line ends with that run's `ETA`.
**Commit afterwards:** `results/runs/` for the 6 runs, plus the one PPO model in `models/ppo/bcppo-sparse-s0/` (3.8).

The 6 runs are the two recipes `bcppo-sparse` (from the BC model) and `scratch-sparse` (random weights), each with seeds 0, 1 and 2. Each run plays 15,000 battles against the default pool (heuristic 0.4, maxpower 0.2, random 0.1, bc 0.3) on the 8 train teams and writes to `checkpoints\ppo\<run>\`. A bcppo run spends its first 5 iterations (1,280 of its 15,000 battles) training only the critic. When a run finishes it copies `config.json` and `log.csv` to `results\runs\<run>\`. The flags are exactly the ones `ppo_seeds.py` will use, so it will recognize these runs and skip them.

### 3.1 Power settings (first)

- Plugged in.
- Settings > System > Power & battery > Power mode: **Best performance**.
- Sleep off on AC power, and closing the lid does nothing (once per machine; same as 1.3):

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```

- Settings > Windows Update > **Pause updates** (so it can't reboot overnight).

The trainer also keeps Windows awake while it runs. **Don't click inside a running window**: a click starts a text selection, which freezes the program the next time it prints (the title bar then starts with "Select"). If that happens, press Esc.

### 3.2 Start the servers (3 standalone windows)

Open three standalone PowerShell windows from the Start menu (not VS Code terminals), S1, S2 and S3. In each, `cd C:\Users\mmans\Desktop\PokeBot`, then one line per window:

S1:
```powershell
.\scripts\start_server.ps1 8003
```
S2:
```powershell
.\scripts\start_server.ps1 8004
```
S3:
```powershell
.\scripts\start_server.ps1 8005
```

Wait until each prints `Worker 1 now listening on 0.0.0.0:<port>`. Leave them open all night and in the morning (the shaped runs reuse them). Leave 8000 (sessions) and 8002 (PokéChamp) alone.

### 3.3 Ctrl+C test (about 2 minutes, in window T1)

Open a standalone window T1 for training (Start menu > Windows PowerShell), then:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
Remove-Item -Recurse -Force "$env:TEMP\pokebot-ctrlc" -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/ppo_train.py --run ctrlc-test --budget-battles 128 --battles-per-iter 32 --opponents random:1 --out "$env:TEMP\pokebot-ctrlc" --port 8003
```

As soon as `it 1/4 | ...` appears, press **Ctrl+C** (iterations take only about 5-10 s here, so if `it 2/4` slips out first, that's fine). It prints `KeyboardInterrupt: wrote ...last.pt (iteration N)` and returns to the prompt within about 10 s. Then run the same command with `--resume`:

```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run ctrlc-test --budget-battles 128 --battles-per-iter 32 --opponents random:1 --out "$env:TEMP\pokebot-ctrlc" --port 8003 --resume
```

**Pass:** it prints `Resuming ctrlc-test at iteration 2/4 (32 battles done)` (one more than the last `it N/4` line before Ctrl+C), continues with `it 2/4`, and ends with `Finished ctrlc-test: 128 battles ...`. Running that last line once more prints `ctrlc-test already finished ...; nothing to do.` If the test fails, don't start the overnight runs. The temp folder needs no cleanup and nothing goes into `results\`.

### 3.4 Launch the runs (3 standalone training windows)

T1 is open already. Open T2 and T3 the same way and `cd C:\Users\mmans\Desktop\PokeBot` in each. Paste one line per window. Each line runs the bcppo seed, then the scratch seed only if the bcppo run succeeded. Pasting the same line again later skips finished runs (`already finished`, exit 0) and resumes unfinished ones (every run has `--resume`, which also starts a run that hasn't begun).

T1 (server 8003):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s0 --init models/bc/bc-best/best.pt --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s0 --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume }
```
T2 (server 8004):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s1 --init models/bc/bc-best/best.pt --seed 1 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8004 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s1 --seed 1 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8004 --resume }
```
T3 (server 8005):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s2 --init models/bc/bc-best/best.pt --seed 2 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8005 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s2 --seed 2 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8005 --resume }
```

### 3.5 What healthy looks like

First `Run bcppo-sparse-s0: from models/bc/bc-best/best.pt, ...`, then one line per iteration (59 per run). A healthy bcppo line looks like this:

```
it 12/59 | 256 battles 12500 dec | win heuristic 66% maxpower 84% random 98% bc 52% | pi -0.0050 v 0.0700 ent 1.180 kl_bc 0.0200 ev 0.50 | drop 0 | 4.50 b/s | ETA 0.9h
```

- **bcppo, iterations 1-5** say `(critic only)`. `pi` and `kl_bc` are exactly 0 there, and `v` (value loss) should fall clearly, roughly 0.13 → 0.06.
- **bcppo afterwards:** `kl_bc` rises slowly and should stay under about 0.1. `ent` stays around 1.0-1.3. The heuristic win rate hovers around 60-75% (it's noisy, about ±8 points per iteration).
- **scratch:** it starts at about 0% vs heuristic, 40-65% vs random and `ent` about 1.7, and the win rates climb slowly. `kl_bc` around 1 is normal (for scratch it only measures distance from BC, it isn't a penalty).
- **Every run:** `drop 0` most of the time, about 4-5 b/s with three running, and `ev` (explained variance) mostly 0.3-0.7.
- **Warning signs:** repeated `TIMEOUT`, `drop` above about 25 every iteration, b/s under 2, or `ent` falling below 0.3. A NaN stops the run by itself (`PPO loss is not finite ... debug_batch.pt`). Occasional `WARNING - Popup message` lines are harmless.

`checkpoints\ppo\<run>\log.csv` gets one row per iteration with the same numbers and more: `win_rate` and `win_<opponent>`, `policy_loss`, `value_loss`, `entropy`, `approx_kl` (should stay below about 0.02), `kl_to_bc`, `clip_frac`, `explained_var`, `kl_coef` (0.1 decaying to 0.02 for bcppo, 0 for scratch), `lr` (0.003 in the 5 warm-up iterations, then 1e-05 for bcppo; 0.0003 for scratch), `critic_only`, `dropped`, `fallback_steps`, `repeat_requests`, `battles_per_s` and `hours`. `ratio_dev_first` must stay tiny (below 1e-3) on every row.

**A run is finished when** its window prints `Copied config.json and log.csv to results/runs/<run>` and `Finished <run>: 15,000 battles in X h`. After that, `checkpoints\ppo\<run>\config.json` says `"finished": true`. A window is done when its scratch run has printed `Finished` and the prompt is back.

### 3.6 If interrupted

Ctrl+C, a crash or a reboot: the run writes `checkpoints\ppo\<run>\last.pt` after every iteration (and again on Ctrl+C or a crash). Make sure that window's server is running (3.2; after a reboot, start all three again), then paste the **same line** into a standalone window. It prints `Resuming <run> at iteration N/59`. A finished bcppo run prints `already finished` and the line moves straight on to the scratch run.

`No Showdown server on localhost:<port>` means that window's server isn't running: restart it (3.2) and paste the line again. If the same error comes back after resuming, keep `checkpoints\ppo\<run>\` as it is (including any `debug_batch.pt`) and bring the window's last ~60 lines to the next Claude Code session.

### 3.7 In the morning: check all 6 finished

```powershell
"bcppo-sparse-s0","bcppo-sparse-s1","bcppo-sparse-s2","scratch-sparse-s0","scratch-sparse-s1","scratch-sparse-s2" | ForEach-Object { "{0,-18} results: {1}" -f $_, (Test-Path "results\runs\$_\log.csv") }
```

All six must say `True`. If one says `False`, paste its window's line again (3.6).

### 3.8 Afterwards: the PPO model and the commit

Copy the one committed PPO model (about 11 MB) with its config and log:

```powershell
New-Item -ItemType Directory -Force models\ppo\bcppo-sparse-s0 | Out-Null
Copy-Item checkpoints\ppo\bcppo-sparse-s0\best.pt, checkpoints\ppo\bcppo-sparse-s0\config.json, checkpoints\ppo\bcppo-sparse-s0\log.csv models\ppo\bcppo-sparse-s0\
```

Then commit and push:

```powershell
git status --short results/runs models/ppo
git add results/runs/bcppo-sparse-s0 results/runs/bcppo-sparse-s1 results/runs/bcppo-sparse-s2 results/runs/scratch-sparse-s0 results/runs/scratch-sparse-s1 results/runs/scratch-sparse-s2 models/ppo/bcppo-sparse-s0
git commit -m "PPO sparse runs: configs, logs, bcppo-sparse-s0 model"
git pull --rebase
git push
```

Don't add `checkpoints\` (git-ignored; the other models stay there) or `results\checks\last.json`. **Leave the 8003-8005 servers running** for the shaped runs; close the T1-T3 windows.

---

## 4. Tonight: all 9 runs (2026-12-12)

**Commit:** branch `ppo`, "Add potential-based shaped reward; RUNBOOK: all 9 runs tonight" or later.
**Runtime:** about 15 minutes of setup (servers one at a time, the Ctrl+C test), then about **3-3.5 hours** for the three back-to-back runs in each window (plan for up to 4.5 h). Measured this session with three runs at once, 256 battles per iteration and the default pool: **4.3-5.0 battles/s each, about 4.6 on average**. So one 15,000-battle run takes **about 55-65 minutes** (scratch runs slow down a little as their battles get longer). Every iteration line ends with that run's `ETA`. Started at 23:30, all three windows should be done by about 03:00 (04:00 at the latest).
**Commit afterwards:** `results/runs/` for the 9 runs, plus `models/ppo/bcppo-sparse-s0/` and `models/ppo/scratch-sparse-s0/` (4.8).

The 9 runs are three recipes with seeds 0, 1 and 2:

- `bcppo-sparse`: from the BC model, +1 / -1 / 0 at the end of a battle.
- `bcppo-shaped`: from the BC model with `--reward shaped`: the same outcome plus potential-based shaping on HP and Pokémon left (Ng et al., 1999; Phi stays within ±0.5, so the critic's shaped returns stay within ±1.5 and `--value-scale 1.5` fits them).
- `scratch-sparse`: random weights, sparse reward.

Each run plays 15,000 battles against the default pool (heuristic 0.4, maxpower 0.2, random 0.1, bc 0.3) on the 8 train teams and writes to `checkpoints\ppo\<run>\`. A bcppo run spends its first 5 iterations (1,280 of its 15,000 battles) training only the critic. When a run finishes it copies `config.json` and `log.csv` to `results\runs\<run>\`. The flags are exactly the ones `ppo_seeds.py` will use (`--budget-battles 15000 --value-scale 1.5 --device cpu --threads 4`, default opponents, `--out` and `--critic-warmup-lr`), so it will recognize these runs and skip them.

### 4.1 Power settings (first)

- Plugged in.
- Settings > System > Power & battery > Power mode: **Best performance**.
- Sleep off on AC power, and closing the lid does nothing (once per machine; same as 1.3):

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```

- Settings > Windows Update > **Pause updates** (so it can't reboot overnight).

The trainer also keeps Windows awake while it runs. **Don't click inside a running window**: a click starts a text selection, which freezes the program the next time it prints (the title bar then starts with "Select"). If that happens, press Esc.

### 4.2 Start the servers, one at a time (3 standalone windows)

The start script runs `npm install` when needed, and three at once can trip over each other, so start them **one after the other**. Open a standalone PowerShell window from the Start menu (not a VS Code terminal), S1, and run:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\start_server.ps1 8003
```

Wait until S1 prints `Worker 1 now listening on 0.0.0.0:8003`. Only then open S2 and run:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\start_server.ps1 8004
```

Wait for `Worker 1 now listening on 0.0.0.0:8004`, then open S3:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\start_server.ps1 8005
```

Wait for `Worker 1 now listening on 0.0.0.0:8005`. Leave all three open all night. Leave 8000 (sessions) and 8002 (PokéChamp) alone.

### 4.3 Ctrl+C test (about 2 minutes, in window T1)

Open a standalone window T1 for training (Start menu > Windows PowerShell), then:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
Remove-Item -Recurse -Force "$env:TEMP\pokebot-ctrlc" -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/ppo_train.py --run ctrlc-test --budget-battles 128 --battles-per-iter 32 --opponents random:1 --out "$env:TEMP\pokebot-ctrlc" --port 8003
```

As soon as `it 1/4 | ...` appears, press **Ctrl+C** (iterations take only about 5-10 s here, so if `it 2/4` slips out first, that's fine). It prints `KeyboardInterrupt: wrote ...last.pt (iteration N)` and returns to the prompt within about 10 s. Then run the same command with `--resume`:

```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run ctrlc-test --budget-battles 128 --battles-per-iter 32 --opponents random:1 --out "$env:TEMP\pokebot-ctrlc" --port 8003 --resume
```

**Pass:** it prints `Resuming ctrlc-test at iteration 2/4 (32 battles done)` (one more than the last `it N/4` line before Ctrl+C), continues with `it 2/4`, and ends with `Finished ctrlc-test: 128 battles ...`. Running that last line once more prints `ctrlc-test already finished ...; nothing to do.` If the test fails, don't start the overnight runs. The temp folder needs no cleanup and nothing goes into `results\`.

### 4.4 Launch the runs (3 standalone training windows)

T1 is open already. Open T2 and T3 the same way and `cd C:\Users\mmans\Desktop\PokeBot` in each. Paste one line per window. Each line runs that seed's three trainings back to back: bcppo-sparse, then bcppo-shaped, then scratch-sparse, each starting only if the previous one succeeded (exit code 0). Pasting the same line again later skips finished runs (`already finished`, exit 0, so the line moves on) and resumes unfinished ones (every run has `--resume`, which also starts a run that hasn't begun).

T1 (server 8003):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s0 --init models/bc/bc-best/best.pt --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-shaped-s0 --init models/bc/bc-best/best.pt --reward shaped --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume }; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s0 --seed 0 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8003 --resume }
```
T2 (server 8004):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s1 --init models/bc/bc-best/best.pt --seed 1 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8004 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-shaped-s1 --init models/bc/bc-best/best.pt --reward shaped --seed 1 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8004 --resume }; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s1 --seed 1 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8004 --resume }
```
T3 (server 8005):
```powershell
.venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-sparse-s2 --init models/bc/bc-best/best.pt --seed 2 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8005 --resume; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run bcppo-shaped-s2 --init models/bc/bc-best/best.pt --reward shaped --seed 2 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8005 --resume }; if ($LASTEXITCODE -eq 0) { .venv\Scripts\python.exe scripts/ppo_train.py --run scratch-sparse-s2 --seed 2 --budget-battles 15000 --value-scale 1.5 --device cpu --threads 4 --port 8005 --resume }
```

### 4.5 What healthy looks like

Each run starts with `Run bcppo-sparse-s0: from models/bc/bc-best/best.pt, reward sparse, ...` (shaped runs say `reward shaped`, scratch runs `from scratch`), then one line per iteration (59 per run). A healthy bcppo line looks like this (measured this session, iteration 2 of a short run; the ETA is what a full run would show):

```
it 2/59 | 256 battles 13094 dec | win heuristic 54% maxpower 88% random 100% bc 49% | pi -0.0108 v 0.1022 ent 1.201 kl_bc 0.0014 ev 0.46 | drop 0 | 4.48 b/s | ETA 0.9h
```

- **bcppo, iterations 1-5** say `(critic only)`. `pi` and `kl_bc` are exactly 0 there, and `v` (value loss) should fall clearly, roughly 0.14 → 0.06-0.10.
- **bcppo afterwards:** `kl_bc` rises slowly and should stay under about 0.1. `ent` stays around 1.0-1.3. The heuristic win rate hovers around 55-75% (it's noisy, about ±8 points per iteration).
- **bcppo-shaped** looks like bcppo-sparse (same columns, similar `v` and `ev`; measured: `v` 0.14 → 0.10 over the first two iterations). Its critic predicts the shaped return, which differs from the sparse one by at most 0.5, so its `v` and `ev` aren't directly comparable with the sparse runs'; compare the recipes by win rates.
- **scratch:** it starts at about 0-3% vs heuristic, 30-45% vs random and `ent` about 1.7, and the win rates climb slowly. `kl_bc` around 1.2 is normal (for scratch it only measures distance from BC, it isn't a penalty).
- **Every run:** `drop 0` most of the time, about 4.3-5 b/s with three running, and `ev` (explained variance) mostly 0.3-0.7.
- **Warning signs:** repeated `TIMEOUT`, `drop` above about 25 every iteration, b/s under 2, or `ent` falling below 0.3. A NaN stops the run by itself (`PPO loss is not finite ... debug_batch.pt`), and so does an `AssertionError: |Phi| = ...` in a shaped run (it shouldn't happen; keep the run folder and the window's output). Occasional `WARNING - Popup message` lines are harmless.

`checkpoints\ppo\<run>\log.csv` gets one row per iteration with the same numbers and more: `win_rate` and `win_<opponent>`, `policy_loss`, `value_loss`, `entropy`, `approx_kl` (should stay below about 0.02), `kl_to_bc`, `clip_frac`, `explained_var`, `kl_coef` (0.1 decaying to 0.02 for bcppo, 0 for scratch), `lr` (0.003 in the 5 warm-up iterations, then 1e-05 for bcppo; 0.0003 for scratch), `critic_only`, `dropped`, `fallback_steps`, `repeat_requests`, `battles_per_s` and `hours`. `ratio_dev_first` must stay tiny (below 1e-3) on every row. A healthy row starts like `1,256,13094,0.640625,0.539216,...` (iteration, battles, decisions, win_rate, win_heuristic; measured); the iteration column counts 0 to 58 without gaps.

**A run is finished when** its window prints `Copied config.json and log.csv to results/runs/<run>` and `Finished <run>: 15,000 battles in X h`. After that, `checkpoints\ppo\<run>\config.json` says `"finished": true` and `log.csv` has 59 data rows. A window is done when its scratch run has printed `Finished` and the prompt is back.

### 4.6 If interrupted

Ctrl+C, a crash or a reboot: the run writes `checkpoints\ppo\<run>\last.pt` after every iteration (and again on Ctrl+C or a crash), and the failed run stops the rest of that window's line. Make sure that window's server is running (4.2; after a reboot, start all three again, one at a time), then paste the **same line** into a standalone window. Finished runs print `already finished` and are skipped; the unfinished one prints `Resuming <run> at iteration N/59`; the rest follow.

`No Showdown server on localhost:<port>` means that window's server isn't running: restart it (4.2) and paste the line again. If the same error comes back after resuming, keep `checkpoints\ppo\<run>\` as it is (including any `debug_batch.pt`) and bring the window's last ~60 lines to the next Claude Code session.

### 4.7 In the morning: check all 9 finished

```powershell
foreach ($r in "bcppo-sparse","bcppo-shaped","scratch-sparse") { foreach ($s in 0,1,2) { "{0,-18} results: {1}" -f "$r-s$s", (Test-Path "results\runs\$r-s$s\log.csv") } }
```

All nine must say `True`. If one says `False`, paste its window's line again (4.6).

### 4.8 Afterwards: the PPO models, the servers and the commit

Copy the committed PPO models (about 11 MB each) with their config and log: `bcppo-sparse-s0`, and `scratch-sparse-s0` in case PokéChamp plays it:

```powershell
foreach ($r in "bcppo-sparse-s0","scratch-sparse-s0") { New-Item -ItemType Directory -Force "models\ppo\$r" | Out-Null; Copy-Item "checkpoints\ppo\$r\best.pt", "checkpoints\ppo\$r\config.json", "checkpoints\ppo\$r\log.csv" "models\ppo\$r\" }
```

Close the S1-S3 server windows (8003-8005) and the T1-T3 training windows. Leave 8000 and 8002 alone.

Then commit and push:

```powershell
git status --short results/runs models/ppo
git add results/runs/bcppo-sparse-s0 results/runs/bcppo-sparse-s1 results/runs/bcppo-sparse-s2 results/runs/bcppo-shaped-s0 results/runs/bcppo-shaped-s1 results/runs/bcppo-shaped-s2 results/runs/scratch-sparse-s0 results/runs/scratch-sparse-s1 results/runs/scratch-sparse-s2 models/ppo/bcppo-sparse-s0 models/ppo/scratch-sparse-s0
git commit -m "PPO runs (sparse and shaped): configs, logs, bcppo-sparse-s0 and scratch-sparse-s0 models"
git pull --rebase
git push
```

Don't add `checkpoints\` (git-ignored; the other models stay there) or `results\checks\last.json`.

---

## 5. Separate Showdown logs per port (2026-12-13)

**Commit:** branch `ppo`, "Separate Showdown logs per port; add showdown_logs check" or later.
**Runtime:** about 5 minutes.
**Commit afterwards:** nothing.

Last night all three servers (8003-8005) shared `pokemon-showdown\logs\`, so they raced on `logs\lastbattle.txt` (the `CRASH: ... ENOENT ... rename 'lastbattle.txt.NEW'` lines) and gave out the same battle numbers, overwriting each other's battle logs. Showdown's crash guard caught every crash and the servers kept serving (it never locks down at this commit). No training battle was lost: every run had 0 dropped battles. From now on, a server started on any port other than 8000 keeps its logs, battle logs and REPL sockets in `pokemon-showdown\logs\port-<port>\`. Port 8000 keeps `logs\`, which `test_parity.py` reads. This changes one line of Showdown's `config\config.js` (added by the start script), not the pinned commit or any game rule.

Two chat-only files are still shared because the pinned Showdown hard-codes their paths: `config\chat-plugins\spotlights.json` (written by every server at midnight) and `seasons.json` (written by an hourly timer). With several servers up you may still see one `CRASH: ... spotlights.json.NEW` around midnight, or one for `seasons.json` on the hour. They're harmless: the crash guard catches them, and they don't touch battles.

### 5.1 Restart servers started before this commit

Close every server window still open from before this commit except 8000: last night's S1-S3 (8003-8005), and PokéChamp's 8002 if it's running. Until they're restarted they still write to the shared `logs\`. The 8000 window can stay: its logs don't move, and the new `config.js` line is already in place.

### 5.2 Start servers one at a time

Whenever you start servers (PokéChamp's 8002, evaluation on 8003+), start them **one after the other** in standalone windows and wait for `Worker 1 now listening on 0.0.0.0:<port>` before starting the next, for example:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\start_server.ps1 8002
```

**Success:** before Showdown starts, the script prints `Logs: C:\Users\mmans\Desktop\PokeBot\pokemon-showdown\logs\port-8002`. For port 8000 it prints `...\pokemon-showdown\logs`. To set up without starting a server: `.\scripts\start_server.ps1 -SetupOnly`.

### 5.3 Check

```powershell
.venv\Scripts\python.exe scripts/check_all.py --only showdown_logs
```

**Success:** `showdown_logs` is `PASS` with `lastbattle.txt, battle logs and REPL sockets separate per port`. (Since entry 7 this check is called `server_ports_isolated`; use entry 7.3.) If it says the per-port logs line is missing, run `.\scripts\start_server.ps1 -SetupOnly` once and check again.

### 5.4 If interrupted

Everything here can be rerun. The start script adds its `config.js` line only once.

### 5.5 Afterwards

**Commit nothing.** The battle logs under `pokemon-showdown\` are git-ignored. Entry 4's commit (4.8: `results/runs/` for the 9 runs and `models/ppo/`) is separate and still to do if you haven't pushed it.

## 6. PokéChamp head-to-head: BC today, bcppo-sparse-s0 tonight (2026-12-13)

**Commit:** branch `ppo`, "Add PokeChamp head-to-head (serve, runner, loader)" or later.
**Needs:** PokéChamp set up at `C:\Users\mmans\Desktop\pokechamp` (commit `f5c359e`, `uv sync` done) and Ollama with `llama3.1:8b`: steps 1-3 of [scripts/pokechamp/README.md](../scripts/pokechamp/README.md). Both were already in place for the smoke test.
**Servers:** only the Showdown server on **8002**, in its own standalone window. Nothing on 8000 or 8003+ is needed, and nothing else should use the GPU while these run.
**Runtime:** (a) until 21:30 plus the battle in progress (up to about 20 min); (b) until 10:00 plus the battle in progress.
**Commit afterwards:** `results/pokechamp/*.jsonl` and `results/pokechamp/serve/` (6.4).

PokéChamp (minimax, optimized path, K=2, temperature 0.3, `llama3.1:8b`, with the one bug fix described in the README) takes about 47 s per decision on the RTX 5060, against about 2 ms for ours, so a battle takes 15-22 minutes and **about 30-35 battles fit in 10 hours**. At about 30 battles the win rate's 95% interval is roughly ±17 points. `-N 100` stays as the target so a later session can add battles to the same files.

### 6.1 Server on 8002

Standalone window 1 (Start menu). Skip if it's already up:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\start_server.ps1 8002
```

Wait for `Worker 1 now listening on 0.0.0.0:8002`. Ollama runs in the background on its own (tray icon); `ollama list` should show `llama3.1:8b`.

### 6.2 (a) Today: vs BC until 21:30

Standalone window 2:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\bc\bc-best\best.pt -AgentName bc -N 100 -Until 21:30
```

**Success:** `PokeChamp is logged in.`, then one `Battle k/100` block per battle ending in `win/loss/tie in N turns vs <team>; ...`. Mostly `win`/`loss`; a few `timeout` or `error` are tolerated (they are left out of the win rate). It ends with `Past 21:30; starting no new battles` and `Our side finished (exit code 0)`, with about 30-35 lines in `results\pokechamp\bc.jsonl` for a full 10-hour block (fewer if started later). If something looks stuck, `Get-Content results\pokechamp\logs\bc-serve.log -Tail 20 -Wait` in another window shows PokéChamp's side live.

### 6.3 (b) Tonight: vs bcppo-sparse-s0 until 10:00

Only after window 2 has printed `Our side finished`. In the same window 2 (or a new standalone one):

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\ppo\bcppo-sparse-s0\best.pt -AgentName bcppo-sparse-s0 -N 100 -Until 10:00
```

**Success:** as in 6.2, ending with `Past 10:00` and about 30-40 lines in `results\pokechamp\bcppo-sparse-s0.jsonl`. No split with scratch-sparse-s0: that needed 150+ battles per night.

### 6.4 If interrupted

Rerun the same command in a standalone window. It counts the lines already in `results\pokechamp\<agent>.jsonl` and carries on; nothing is overwritten. A battle cut off mid-game is not recorded, so at most one battle is lost. If PokéChamp's side crashes, the launcher restarts it after 15 s by itself. If the launcher says port 8002 is closed, start the server (6.1) first; if it says Ollama or the model is missing, start Ollama from the Start menu.

### 6.5 Afterwards

After each run (or both together the next morning):

```powershell
.venv\Scripts\python.exe -c "from pokebot.eval.pokechamp import load_pokechamp_results as L; import json; print(json.dumps(L('results/pokechamp'), indent=2))"
git add results/pokechamp/*.jsonl results/pokechamp/serve/
git commit -m "PokeChamp results: bc and bcppo-sparse-s0"
git pull --rebase
git push
```

The first line prints wins, losses, ties, timeouts, errors and the win rate with its 95% interval per agent. `results\pokechamp\logs\` is git-ignored on purpose (large console logs); don't force-add it.

## 7. Showdown ports isolated: check and restart status (2026-12-13)

**Commit:** branch `ppo`, "Add server_ports_isolated check; document shared Showdown files" or later.
**Runtime:** under a minute. **Servers:** none needed for the check. Leave 8000 and 8002 running.
**Commit afterwards:** nothing.

### 7.1 What changed

Nothing about how servers run. Entry 5's fix is unchanged: on any port but 8000, `start_server.ps1 <port>` sets `POKEBOT_SHOWDOWN_LOGSDIR`, and one line it adds to `pokemon-showdown\config\config.js` turns that into Showdown's `logsdir` and REPL socket folder, so `lastbattle.txt`, battle logs, chat logs and REPL sockets live in `pokemon-showdown\logs\port-<port>\`. Port 8000 keeps `logs\`. This session added:

- `-PrintLogsDir` (`--print-logs-dir` in the `.sh` twin), which prints a port's logs folder and exits without changing anything, e.g. `.\scripts\start_server.ps1 8003 -PrintLogsDir`.
- The check `server_ports_isolated` (replaces `showdown_logs`). It asks the start script for the folders of 8000, 8003 and 8004, then loads Showdown's own config with each one, and passes only if every port's `lastbattle.txt`, battle logs and REPL sockets are in its own folder.
- Corrected comments: `logs\errors.txt` is **not** per port. Showdown fixes that path before it reads `config.js`, so every server appends to the same file. Appending doesn't race the way `lastbattle.txt`'s rename did. Still shared, as entry 5 said: `config\` (`spotlights.json` at midnight, `seasons.json` hourly, at worst a harmless `CRASH` line).

`overnight.py` (not written yet) will start its servers by running `start_server.ps1 <port>` on 8003+, one at a time, so it gets the same folders.

### 7.2 Restarts

None needed. **8000** (started 12 Dec, 20:46) uses `logs\` by design, before and after the fix. **8002** (started 13 Dec, 09:44, after entry 5's commit) already writes to `logs\port-8002\`. If you ever start PokéChamp's 8002 from an older checkout, check that the window printed `Logs: ...\logs\port-8002` before Showdown started.

### 7.3 Check

```powershell
.venv\Scripts\python.exe scripts/check_all.py --only server_ports_isolated
```

**Success:** `server_ports_isolated` is `PASS` with `3 ports, separate logs folders via POKEBOT_SHOWDOWN_LOGSDIR`. If it says the per-port logs line is missing, run `.\scripts\start_server.ps1 -SetupOnly` once and check again.

### 7.4 If interrupted

Rerun the check; it writes nothing.

### 7.5 Afterwards

**Commit nothing.**

## 8. Evaluation matrix, Elo, cost and RESULTS.md (2026-12-13)

**Commit:** branch `ppo`, "Add eval_matrix: evaluation matrix, Elo, cost, RESULTS.md" or later.
**Servers:** **8003** and **8004** for the evaluation (tonight `overnight.py` starts them itself). PokéChamp keeps running on **8002** (entry 6), untouched. 8000 is not needed.
**Runtime:** about 1-2 hours for the full matrix (about 52,800 battles: 9 runs + BC x 3 bots x 2 team sets x 2 modes at 400-448 battles each, plus 1,872 Elo battles). This is estimated from the session's quick run, which played about 11 battles/s on one server. Then a few seconds for the report.
**Commit afterwards:** `results/<date>/` and `results/RESULTS.md` (8.6).

`scripts/eval_matrix.py` plays every agent (BC and every finished run in `checkpoints/ppo`) against random, maxpower and heuristic on the held-out and the train teams, greedy and sampled. Then it plays the Elo round robin (bot vs bot, and BC vs seed 0 of each recipe) and, last and alone, the CPU cost cell. It writes one JSON per cell to `results/<date>/` and rebuilds `results/RESULTS.md`. A cell that fails or runs over 60 minutes writes nothing and is retried on the next run. Tonight's CPU cost overlaps with PokéChamp, so RESULTS.md marks it **provisional** until 8.4.

### 8.1 Tonight: what overnight.py runs

`overnight.py` runs this after starting 8003 and 8004 one at a time (entry 9); its evaluation folder is the `eval_out` in `results\overnight\plan.json`, decided once at launch. To run it by hand instead: start `.\scripts\start_server.ps1 8003` in standalone window S1, wait for `Worker 1 now listening on 0.0.0.0:8003`, then `.\scripts\start_server.ps1 8004` in window S2 and wait the same way. Then in standalone window E1:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
$d = Get-Date -Format yyyy-MM-dd
.venv\Scripts\python.exe scripts/eval_matrix.py --checkpoints-dir checkpoints/ppo --out results/$d --parallel 2 --base-port 8003
```

**Success:**
- It prints `Agents: bc, bcppo-shaped-s0, ...` (10 agents) and `129 matrix/Elo cells and 1 cost cells to play (52,816 battles)`.
- Then `[8003] DONE ...` and `[8004] DONE ...` lines, then `[8003] DONE cost/cpu: ...`.
- It ends with `Wrote results\RESULTS.md, ...` and exit code 0 (`echo $LASTEXITCODE` prints `0`). `results\RESULTS.md` has no `missing` in any table.

A `FAILED <cell>: ...` line is not fatal: the run carries on, ends with `Some cells failed or are missing; run the same command again to retry them.` and exit code 1. Rerun the same command (8.3).

### 8.2 PokéChamp results that arrive later

After PokéChamp's runs (entry 6) add lines to `results\pokechamp\*.jsonl`, merge them in without playing anything. The first line reads the evaluation folder `overnight.py` chose at launch (e.g. `results/2026-12-13`), so it stays right after midnight; if you ran 8.1 by hand, set `$d = "results/<date>"` with that folder instead:

```powershell
$d = (Get-Content results\overnight\plan.json | ConvertFrom-Json).eval_out; $d
.venv\Scripts\python.exe scripts/eval_matrix.py --out $d --report-only
```
 **Success:** `Report only: played 0 battles` and `Wrote results\RESULTS.md, ...`. The PokéChamp column shows `n=` for every agent that played it, and Elo has a `pokechamp` row.

### 8.3 If interrupted

Under `overnight.py`, rerun it (entry 9.6). By hand: rerun the 8.1 command with the same `--out` folder (type the date instead of `$d` if it's past midnight). Finished cells are skipped; only missing or failed ones are played. If a server window died, restart it first (one at a time).

### 8.4 Monday, after PokéChamp stops at 10:00: clean cost numbers

With nothing else running on the laptop, start only 8003 (window S1, as in 8.1), then:

```powershell
$d = (Get-Content results\overnight\plan.json | ConvertFrom-Json).eval_out; $d
Remove-Item "$d\cost\cpu.json", "$d\cost\cuda.json" -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/eval_matrix.py --out $d --cost-only --cost-devices cpu cuda --base-port 8003
```

The first line prints the evaluation folder (e.g. `results/2026-12-13`).

**Success:** two `DONE cost/...` lines (64 battles each, about a minute), and RESULTS.md section 4 shows CPU and CUDA ms per decision with no **Provisional** note. If the note is still there, port 8002 was still up: close PokéChamp's server and run both lines again. Close window S1 afterwards.

### 8.5 If something looks stuck

Each worker's full output, including poke-env's warnings, is in `results\<date>\logs\worker-<port>.log`. A worker that finishes no cell for 65 minutes is killed; its cells are retried on the next run.

### 8.6 Afterwards

After 8.1 (and again after 8.2 or 8.4), with `$d` from 8.2:

```powershell
git add $d results/RESULTS.md
git commit -m "Evaluation matrix $d: results, Elo, cost, RESULTS.md"
git pull --rebase
git push
```

Don't add `checkpoints\` or `results\checks\last.json`.

## 9. Sunday night: overnight.py (2026-12-13)

**Commit:** branch `ppo`, "Add ppo_seeds.py and overnight.py; check_all --cpu-only" or later.
**Servers:** `overnight.py` starts and stops its own on **8003** and **8004** (one at a time, each with its own `pokemon-showdown\logs\port-<port>\`). PokéChamp keeps **8002** (entry 6) and your session server keeps **8000**. Don't touch either, and don't start anything on 8003-8004 yourself.
**Runtime:** tonight is evaluation only, because all 9 runs are finished and get skipped: about 5 minutes for servers and calibration, then about **1.2 hours** of evaluation (130 cells, 52,816 battles, at the 13 battles/s measured this session with PokéChamp running). Started at 22:00, it should be done by about 23:30. `--until 07:00` only limits when new training runs may start.
**Commit afterwards:** `results/runs`, the evaluation folder (e.g. `results/2026-12-13`), `results/RESULTS.md` and `results/overnight` (9.7).

`overnight.py` does the whole night unattended:
- It checks the 9 runs' configs (`ppo_seeds.py --check-only`) and starts 8003, then 8004.
- It measures speed for about 3 minutes and writes `results\overnight\plan.json`: runs left, cells left, expected finish vs 07:00, and what would be left out.
- It trains anything left (nothing tonight), then runs `eval_matrix.py --checkpoints-dir checkpoints/ppo --out <eval folder> --parallel 2 --base-port 8003`.
- It copies every finished run's `config.json` and `log.csv` to `results\runs\`, checks with `git check-ignore` that nothing it wrote is ignored, prints the git commands and stops its two servers.

The evaluation folder is chosen **once at launch** (`results/<date of launch>`, kept in `plan.json` as `eval_out`), so a night that crosses midnight stays in one folder. It restarts a server that dies, keeps Windows awake, and logs everything to `results\overnight\overnight.log`. `--parallel 2`, because PokéChamp shares the laptop.

### 9.1 Before launch (about 21:50)

- Plugged in. **Lid open**, or Settings > System > Power & battery > "Lid & power button controls" > "When I close the lid": **Do nothing** (on AC). `overnight.py` keeps Windows from sleeping when idle, but that doesn't stop the sleep the lid causes. Entry 1.3's `powercfg` lines set this too.
- Windows Update paused (Settings > Windows Update > Pause updates).
- PokéChamp's 6.3 run can keep going; it uses 8002 and the GPU, and overnight.py uses neither.

Check that ports 8003 and 8004 are free (in any PowerShell window, from the repo root):

```powershell
8003,8004 | ForEach-Object { "{0}: {1}" -f $_, $(if (Test-NetConnection localhost -Port $_ -InformationLevel Quiet -WarningAction SilentlyContinue) { "IN USE" } else { "free" }) }
```

Both must say `free`. If one says `IN USE`, close the window running a server there (an old S1/S2 from entries 3-8). `overnight.py` checks this too and refuses to start if either is taken.

### 9.2 Launch (about 22:00, standalone window O1)

Open a standalone PowerShell window from the Start menu (not a VS Code terminal) and run:

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.venv\Scripts\python.exe scripts/overnight.py --parallel 2 --base-port 8003 --until 07:00
```

Leave the window open and don't click inside it (a click freezes its output until you press Esc).

**What you should see in the first ~5 minutes:**
- 9 lines `<run>  finished, skip`.
- `Server 8003 is listening (logs: pokemon-showdown/logs/port-8003/, ...)`, then the same for 8004.
- `Calibrating evaluation for about 180 s`, then `Evaluation: ~13 battles/s on 2 servers`.
- The plan: `Runs: 9 of 9 finished, 0 left`, `Evaluation folder: results/2026-12-13`, `Evaluation: 130 of 130 cells left (52,816 battles, about 1.2 h) for 10 agents`, `Expected finish Sun 23:3x vs --until Mon 07:00: everything fits`.
- Then `=== evaluating ===` and `[8003] DONE cells/...` lines.

### 9.3 Checking on it

From any PowerShell window at the repo root:

```powershell
Get-Content results\overnight\status.txt
Get-Content results\overnight\overnight.log -Tail 20 -Wait
```

`status.txt` is rewritten every minute. It shows:
- the phase
- ETA vs 07:00
- the evaluation folder
- `Servers: 8003 up (0 restarts), 8004 up (0 restarts)`
- each run's state
- `Evaluation (BC + runs finished so far): N of 130 cells done`
- `Failures: none`

Stop the second command with Ctrl+C; it doesn't affect the job.

### 9.4 Success

The window ends with:
- `=== done ===` and `Stopped server 8003` / `Stopped server 8004`
- the git commands (9.7)
- `Everything finished.`

`echo $LASTEXITCODE` prints `0`. `results\overnight\summary.json` says `"ok": true`, and `results\RESULTS.md` has no `missing` in its tables (cost stays **provisional** until entry 8.4). On failure the window ends with `FAILURES:` and one line each, and the exit code is 1. It still copies the runs, checks git-ignore and prints the git commands.

### 9.5 Training on another night

The same command trains whatever isn't finished first: seed-major, 2 at a time. A failed run is retried once with `--resume`. No new run starts once the time left is less than one run plus the evaluation, and the plan lists those runs under "likely left out". Add `--all-rewards` for scratch-shaped, and `--seeds 0 1 2 3` for more seeds. `--dry-run` stops after the plan (it still starts the servers and calibrates).

### 9.6 If interrupted

Ctrl+C, a crash, a reboot or a closed window: the servers it started go with it (after a reboot, check 9.1's ports again). Rerun the **same command** in a standalone window. It skips finished runs and finished evaluation cells. Within a day of the first launch it reuses the same evaluation folder (it says `Re-using the unfinished evaluation folder ...`), so nothing is replayed. A server that dies during the night is restarted by itself (`Server 8003 exited ...; restarting it`, and the restart count in `status.txt`).

### 9.7 In the morning: commit results/

The window prints these commands with the real folder filled in. To rebuild them from `plan.json`:

```powershell
$d = (Get-Content results\overnight\plan.json | ConvertFrom-Json).eval_out; $d
Get-Content results\overnight\summary.json
git status --short results
git add results/runs $d results/RESULTS.md results/overnight
git commit -m "Overnight $d: evaluation matrix, RESULTS.md"
git pull --rebase
git push
```

`$d` is the evaluation folder (e.g. `results/2026-12-13`). There are no `.pt` files under `results/`. Don't add `checkpoints\`, `results\checks\` or `results\pokechamp\` (PokéChamp's results are committed by entry 6.5, then merged into RESULTS.md with 8.2, which uses the same `$d`).
