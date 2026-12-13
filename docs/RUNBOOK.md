# PokeBot Runbook

Commands for Andy's machine, newest entry last. Each entry says what to pull, what to run, how long it takes, what success looks like, and what to push.

Conventions for every entry:

- Run commands in **Windows PowerShell from the repo root** (the `PokeBot` folder), one line at a time. The venv doesn't need activating: every command calls `.venv\Scripts\python.exe` directly.
- "Window 1", "Window 2", ... are separate PowerShell windows, each `cd`'d to the repo root. Leave server windows open for the whole job.
- If something fails, send Kazi: the command you ran, the last ~60 lines of its output (copy them from the window), and `results\checks\last.json` if it exists.

---

## 1. Machine setup and first check (2026-12-12)

**Pull:** branch `ppo`, the commit titled "Add check_all.py and RUNBOOK; pin Showdown" or later.
**Runtime:** about 15-25 minutes the first time (mostly downloads), then about 2 minutes for the checks.
**Pushes:** nothing.

### 1.1 Print your specs

Paste this one line into PowerShell and keep its output (send it to Kazi along with the results):

```powershell
$c = [Environment]::ProcessorCount; $ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB); $gpu = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join ", "; $nv = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue); $n = if ($c -ge 6) { 3 } else { 2 }; "Cores (logical): $c   RAM: $ram GB   GPU: $gpu   NVIDIA: $nv   -> use $n windows/servers for parallel jobs"
```

This entry needs only **one** server (port 8000). The windows/servers number is for later entries that run jobs in parallel.

### 1.2 Prerequisites

Check that Git, Python (3.10+, tested on 3.14) and Node.js (tested on v22 and v24) are installed. Each command should print a version:

```powershell
git --version
py --version
node --version
```

Install whatever is missing (git-scm.com, python.org, nodejs.org LTS), then open a new PowerShell window. Keep the repo **outside OneDrive** or any synced folder, and on a short path (e.g. `C:\Users\<you>\PokeBot`).

### 1.3 Get the code

If you don't have the repo yet:

```powershell
git clone https://github.com/ac8736/PokeBot.git
cd PokeBot
```

If you already have it, `cd` into it and make sure `git status` shows no local changes. Then, in both cases:

```powershell
git fetch
git checkout ppo
git pull
git log --oneline -1
```

The last line should show the commit named under **Pull** above (or a later one).

### 1.4 Python environment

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

**Only if 1.1 printed `NVIDIA: True`:** install the CUDA build of torch. Run `nvidia-smi` first. The "CUDA Version" at its top right must be 13.2 or higher; if it's lower, update the NVIDIA driver first or skip this step (PPO runs on the CPU by default anyway). `--force-reinstall` matters, or pip keeps the CPU build:

```powershell
.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

Check the environment:

```powershell
.venv\Scripts\python.exe scripts/check_env.py
```

It prints the versions and `GPU: yes (...)` (CUDA build) or `GPU: no (running on CPU)`. Both are fine.

### 1.5 Power settings for overnight runs

Later entries run overnight. Keep the machine plugged in and stop it from sleeping or hibernating on AC power:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

On a laptop, also make closing the lid do nothing on AC power:

```powershell
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```

Before an overnight run, also pause Windows Update (Settings > Windows Update > Pause updates) so it can't restart the machine. To restore normal sleep later: `powercfg /change standby-timeout-ac 30`.

### 1.6 Start the server (Window 2)

Open a second PowerShell window, `cd` to the repo root, and run:

```powershell
.\scripts\start_server.ps1
```

The first time, it clones the Showdown server, checks out the pinned commit `e5d26285a`, runs `npm install` and creates its config, so it takes a few minutes. If you already had a `pokemon-showdown\` folder, it moves it to that commit (printing `Checking out Showdown commit e5d26285a` if it was on another one) and reruns `npm install` once. The server is ready when it prints `Worker 1 now listening on 0.0.0.0:8000`. Leave this window open.

### 1.7 Run the checks (Window 1)

Back in the first window:

```powershell
.venv\Scripts\python.exe scripts/check_all.py
```

**Success** (about 2 minutes): a table where `env`, `bc_loads`, `gitignore`, `smoke`, `actions`, `parity` and `bc_strength` are `PASS`; `replay` and `labels` are `SKIP` (`no data/raw/gen9ou`, expected, since you don't need the dataset); and the last line reads `7 passed, 0 failed, 2 skipped`. Then check the exit code:

```powershell
if ($LASTEXITCODE -eq 0) { "ALL CHECKS PASSED" } else { "CHECKS FAILED: send Kazi the output" }
```

If it prints `No Showdown server on localhost:8000`, the server in Window 2 isn't running or isn't ready yet. Wait for `Worker 1 now listening`, then run the checks again.

### 1.8 If interrupted

Everything here can be rerun safely. Start from the step that was cut off: the server script picks up where it left off (no re-clone; `npm install` only reruns if it didn't finish). If a pip install was cut off, rerun its line. If `import torch` then fails with `No module named 'torch.torch_version'`, rerun the CUDA line (or `.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.15.0` without a GPU).

### 1.9 Afterwards

**Push nothing.** `git status` will show `results/` as untracked (`results\checks\last.json`, written by the checks); leave it uncommitted. Stop the server with Ctrl+C in Window 2 when you're done.

Send Kazi your specs line from 1.1 and either "all checks passed" or, if anything failed: the command, the last ~60 lines of its output, and `results\checks\last.json`.

---

## 2. Held-out teams: re-run the checks (2026-12-12)

**Pull:** branch `ppo`, the commit titled "Add held-out Gen 9 OU teams and train/held-out split" or later.
**Runtime:** about 2-3 minutes.
**Pushes:** nothing.

This adds 8 teams (`teams/*_gen9ou.txt`), the split `teams/splits.json` (8 train teams, 4 held-out), `--team-set {train,heldout,all}` in `scripts/bc_play.py`, and two checks: `teams` (every team passes the pinned server's validator, run through Node) and `heldout_smoke` (BC plays the held-out teams against the random bot). Nothing runs in parallel, so the core count doesn't matter here; for the record, print it as in 1.1:

```powershell
$c = [Environment]::ProcessorCount; $gpu = (Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }) -join ", "; $n = if ($c -ge 6) { 3 } else { 2 }; "Cores (logical): $c   GPU: $gpu   -> use $n windows/servers for parallel jobs (this entry: 1 server)"
```

### 2.1 Update (Window 1)

```powershell
git pull
git log --oneline -1
```

### 2.2 Start the server (Window 2)

One server, port 8000, as in 1.6: `.\scripts\start_server.ps1`, and wait for `Worker 1 now listening on 0.0.0.0:8000`.

### 2.3 Run the checks (Window 1)

```powershell
.venv\Scripts\python.exe scripts/check_all.py
if ($LASTEXITCODE -eq 0) { "ALL CHECKS PASSED" } else { "CHECKS FAILED: send Kazi the output" }
```

**Success:** `teams` is `PASS` with the note `12 teams valid for gen9ou, 6 Pokemon with 4 moves each`, `heldout_smoke` is `PASS` with about `16/16 wins on held-out teams` (it needs at least 12), and the last line reads `9 passed, 0 failed, 2 skipped`.

If `teams` fails with `node is not on PATH`, install Node.js (1.2) and open a new window. If it says a team is `INVALID`, your `pokemon-showdown` folder isn't on the pinned commit: rerun `.\scripts\start_server.ps1` once, which moves it there.

### 2.4 If interrupted

Just rerun 2.3; nothing is written except `results\checks\last.json`.

### 2.5 Afterwards

**Push nothing** (leave `results\checks\last.json` uncommitted). Stop the server with Ctrl+C in Window 2.

If anything failed, send Kazi: the command, the last ~60 lines of its output, and `results\checks\last.json`.
