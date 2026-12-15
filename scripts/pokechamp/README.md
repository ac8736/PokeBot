# PokeBot vs PokéChamp

Our models play [PokéChamp](https://github.com/sethkarten/pokechamp) (Karten et al., *PokéChamp: an Expert-level Minimax Language Agent*, 2025) in Gen 9 OU on the held-out teams, with both sides on this laptop: PokéChamp's LLM runs locally in Ollama on the RTX 5060, our network on the CPU. No paid APIs.

The games against bcppo-sparse-s0 were played on Andy's machine (RTX 5070) with the same PokéChamp commit, model and settings; the `gpu` field of each JSONL line says where. Both agents' win rates are valid, but latency only compares on one machine, so the cost comparison uses the laptop's games (against bc) only.

## What is played

PokéChamp runs **as shipped** at commit `f5c359e`, with its LLM on Ollama `llama3.1:8b`:

| Setting | Value | Where it comes from |
| --- | --- | --- |
| Player | `LLMPlayer` built as `local_1v1.py`'s `get_llm_player` does for `pokechamp` in gen9ou | PokéChamp |
| Algorithm | `prompt_algo="minimax"`, `use_optimized_minimax=True` | PokéChamp's minimax agent and its default path |
| Search depth | `K=2` (root at depth 1, so one turn of player + opponent moves, leaves scored by the LLM) | `LLMPlayer` default |
| Temperature | 0.3 | `local_1v1.py` default |
| Ollama | `num_predict` 8192, `num_ctx` 8192 (PokéChamp's backend; per-call `max_tokens` are effectively ignored) | PokéChamp |
| Battles at once | 1 | poke_env default |

**This is PokéChamp's optimized ("Fast") minimax path.** Before searching, the LLM decides whether to search at all or just play the damage calculator's move. The paper (Section 5.3, "PokéChamp-Fast") reports this variant as weaker than its standard `tree_search` (Elo 1150-1310 vs 1300-1500 on the ladder). We keep it because it is what the shipped code runs by default, and the standard path would be slower still on this laptop.

**One bug fix, applied from `serve_pokechamp.py` (no edit inside `../pokechamp`):** `tree_search_optimized` prints two names it never defines (`depth`, `evaluated_nodes`). The `NameError` is caught by its own `except`, so without the fix every finished search is thrown away and the damage-calculator move is played instead. Defining both names lets the search result through; their values are only printed. Every result line records this in `pokechamp_settings.patch`.

Not changed, only measured or guarded:

- Every decision and every Ollama call is timed; LLM calls per decision are counted.
- PokéChamp's Ollama backend turns any Ollama error into an empty reply and plays on (falling back to the max-damage move). Such calls are retried with backoff (2, 5, 15, 30 s); a call that still fails marks the battle `error`.
- If the server rejects a team, PokéChamp silently swaps in a random team of its own; that battle is logged as `error`, as is any battle whose played team differs from the team file.
- The Ollama client gets the 300 s request timeout PokéChamp's backend declares but never passes on, so a hung Ollama can't block forever.

Teams: both sides use the four held-out teams (`teams/splits.json`). Ours changes every battle and PokéChamp's every four, so each 16 battles cover all 16 pairings (mirrors included). The team PokéChamp actually played is read from the team preview.

## Files

| File | What it is |
| --- | --- |
| `scripts/pokechamp/run_vs_pokechamp.ps1` (`.sh`) | The launcher: checks the server and Ollama, starts PokéChamp's side hidden in the background (restarting it if it crashes), waits until it's logged in, then runs our side in the window |
| `scripts/pokechamp/serve_pokechamp.py` | PokéChamp's side. Runs in PokéChamp's own uv environment and never imports `pokebot` |
| `scripts/vs_pokechamp.py` | Our side, in our `.venv`. Challenges PokéChamp, forfeits a battle still running after 45 minutes (`timeout`), resumes from the line count, honours `--n` and `--until`, keeps Windows awake |
| `pokebot/eval/pokechamp.py` | `load_pokechamp_results("results/pokechamp")`: wins, losses, ties, timeouts, errors, win rate with a Wilson 95% interval, mean ms per decision on each side |

Outputs (all committed):

| Path | Contents |
| --- | --- |
| `results/pokechamp/<agent>.jsonl` | One line per battle from our side: `agent, checkpoint, mode, our_team, opp_team, result (win/loss/tie/timeout/error), turns, our_ms_per_decision, pokechamp_ms_per_decision, pokechamp_settings, model, gpu, timestamp` |
| `results/pokechamp/serve/<agent>.jsonl` | One line per battle from PokéChamp's side: latency spread per decision and per Ollama call (mean, median, p90, max), LLM calls per decision and their histogram, Ollama retries and failures, problems, settings |
| `results/pokechamp/serve/<agent>.log` | PokéChamp's side's own event log (battles, retries, errors); git-ignored, kept on disk only |

PokéChamp's full console output (prompts, LLM replies, tracebacks) is appended to **`results\pokechamp\logs\<agent>-serve.log`**, with a `=====` header line each time its side starts or restarts. It is git-ignored (large) and is the first place to look if a run hangs overnight. PokéChamp's own battle logs and replays go to `checkpoints\pokechamp\<its username>\` (git-ignored).

## Setup from scratch

Once per machine. The repo's own setup ("Setup" in the [README](../../README.md): `.venv`, Node.js, the Showdown server) comes first.

1. **uv** (Python project manager PokéChamp uses), in any PowerShell window:
   ```powershell
   winget install --id astral-sh.uv -e
   ```
   Open a new window afterwards so `uv` is on PATH.
2. **PokéChamp**, next to this repo (`C:\Users\mmans\Desktop\pokechamp`):
   ```powershell
   cd C:\Users\mmans\Desktop
   git clone https://github.com/sethkarten/pokechamp.git
   cd pokechamp
   git checkout f5c359e
   uv sync
   uv run python -c "import sys; print(sys.version)"
   ```
   Never install PokéChamp or its `poke_env` into our `.venv`: it bundles its own fork of an older poke-env.
3. **Ollama** from <https://ollama.com/download> (it then runs in the background, on `localhost:11434`), then:
   ```powershell
   ollama pull llama3.1:8b
   ollama pull llama3.2:1b
   ollama list
   ```
   `llama3.2:1b` is only for quick smoke tests.
4. **Showdown server on 8002**, in its own standalone PowerShell window (Start menu, not a VS Code terminal). Wait for `Worker 1 now listening on 0.0.0.0:8002`:
   ```powershell
   cd C:\Users\mmans\Desktop\PokeBot
   .\scripts\start_server.ps1 8002
   ```
5. **Smoke test** (optional, about 15 minutes, 1 battle with the 1B model into a throwaway folder):
   ```powershell
   cd C:\Users\mmans\Desktop\PokeBot
   .\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\bc\bc-best\best.pt -AgentName smoke -N 1 -Model llama3.2:1b -OutDir $env:TEMP\pokechamp-smoke
   ```

## Running the matches

Each run goes in its own **standalone PowerShell window** (Start menu, not a VS Code terminal), with the Showdown server on 8002 already up in another standalone window (setup step 4) and Ollama running. The launcher refuses to start if either is missing. Only one match runs at a time: both use port 8002 and the one GPU.

**How many battles to expect.** With `llama3.1:8b` on the RTX 5060, PokéChamp takes about **47 s per decision** (a depth-2 search of about 5-6 LLM calls of about 7 s each; searches ranged 21-71 s in the smoke test), against about **2 ms** for ours. A full battle takes 15-22 minutes, so **about 30-35 battles fit in a 10-hour block**. The count is limited by local 8B inference speed, not by anything on our side. At about 30 battles per agent the win rate's 95% confidence interval is roughly **±17 points** (Wilson, near 50%), so only large differences between agents are meaningful. `-N 100` is kept as the target so later sessions can resume and add battles to the same file.

A battle still running after 45 minutes is forfeited and logged as `timeout` (`--timeout-min` in `vs_pokechamp.py`); at 8B speed a normal battle never gets near it.

### (a) Today: vs BC, until 21:30

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\bc\bc-best\best.pt -AgentName bc -N 100 -Until 21:30
```

Expect about 30-35 battles for a 10-hour block (fewer if started later in the day). `-Until` stops new battles from starting at 21:30; the battle in progress then finishes, so the window can stay busy until about 21:50. Wait for `Our side finished` in that window before starting (b).

### (b) Tonight: vs bcppo-sparse-s0, until 10:00

```powershell
cd C:\Users\mmans\Desktop\PokeBot
.\scripts\pokechamp\run_vs_pokechamp.ps1 -Checkpoint models\ppo\bcppo-sparse-s0\best.pt -AgentName bcppo-sparse-s0 -N 100 -Until 10:00
```

Expect about 30-40 battles. The night is not split between agents: splitting only made sense if 150+ battles fit in 10 hours, and about 35 do.

### Watching, resuming, reading the results

- The window prints one line per battle (result, turns, ms per decision on each side). `Get-Content results\pokechamp\logs\<agent>-serve.log -Tail 20 -Wait` in another window follows PokéChamp's side live.
- **Resume:** rerun the same command. Our side counts the lines already in `results\pokechamp\<agent>.jsonl` and plays on toward `-N`; nothing is overwritten. If PokéChamp's side crashes, the launcher restarts it after 15 s by itself.
- **Results:**
  ```powershell
  .venv\Scripts\python.exe -c "from pokebot.eval.pokechamp import load_pokechamp_results as L; import json; print(json.dumps(L('results/pokechamp'), indent=2))"
  ```
- **Commit afterwards** (the results files must be in git; the `logs\` folder is ignored on purpose):
  ```powershell
  git add results/pokechamp/*.jsonl results/pokechamp/serve/
  git commit -m "PokeChamp results: <agent>"
  git pull --rebase
  git push
  ```
