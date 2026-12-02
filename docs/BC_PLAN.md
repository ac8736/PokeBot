# Behavior Cloning Plan

How we get from the current demo (random weights) to a network pre-trained on human Gen 9 OU games, ready for PPO.

**Dataset:** [milkkarten/pokechamp](https://huggingface.co/datasets/milkkarten/pokechamp), from the PokéChamp paper (arXiv 2503.04094).

# 1. What We Know About the Data

Everything below was checked on 2026-12-02 against the Hugging Face API and real `gen9ou` rows. Sample logs were replayed through poke-env 0.17.0.

## Layout

| Item | Value |
| --- | --- |
| Files | Parquet, 37 train shards and 5 test shards under `data/`. About 5.6 GB to download, 20 GB uncompressed |
| Rows | 1,916,868 train and 213,356 test (all formats) |
| Columns | `text` (full Showdown log), `gamemode`, `elo` (bucket), `month_year`, `battle_id` |
| `elo` buckets | `1000-1199`, `1200-1399`, `1400-1599`, `1600-1799`, `1800+` |
| License | None stated on the card |

## Gen 9 OU Counts

Full counts from `scripts/bc/download.py` (all 42 shards). No battle appeared twice.

| `elo` | Train | Val | Test |
| --- | --- | --- | --- |
| 1000-1199 | 137,890 | 2,868 | 15,619 |
| 1200-1399 | 133,769 | 2,802 | 15,364 |
| 1400-1599 | 110,176 | 2,222 | 12,547 |
| 1600-1799 | 55,413 | 1,187 | 6,199 |
| 1800+ | 12,706 | 240 | 1,485 |
| **Total** | **449,954** | **9,319** | **51,214** |

- **1600+:** 68,119 train battles. **1400+:** 178,295.
- Months run from December 2023 to March 2025. Almost all battles are from June 2024 to March 2025, about 30-55K a month; the months before June 2024 have under 1,500 each.
- The filtered battles take 813 MB in `data/raw/gen9ou/`.

Each battle gives **two** trajectories (one per player). At roughly 20-30 decisions per side, 1600+ alone gives about 3-4M (state, action) pairs.

## Log Format

The logs are **spectator logs**: they have no `|request|` lines, so we never see a player's private info (full movesets, items, PP, the legal choices the server offered). What they do have:

- `|player|p1|<name>|<avatar>|<rating>`: usernames and ladder ratings
- `|poke|p1|<species>, <gender>|`: team preview, **all 6 species of both teams**
- `|switch|`, `|move|`, `|-terastallize|`, `|cant|`, `|faint|`, `|turn|`, `|upkeep|`, `|win|`
- HP in percent (`66/100`, `0 fnt`, `29/100 par`), from `|rule|hp percentage mod`
- A pivot switch carries its source: `|switch|p1a: landorus|landorus-therian, m|100/100|[from] volt switch`
- Called moves carry their source too, e.g. `|move|...|waterfall|...|[from] sleep talk`
- Chat and UI noise: `|j|`, `|l|`, `|c|`, `|badge|`, `|uhtml|`, `|inactive|`, `|t:|`

**The whole log is lowercased**, including species, moves, nicknames and genders (`dragonite, m`).

## Replaying the Logs With poke-env

poke-env's `Battle.parse_message` can rebuild the battle from either player's side with no server. Our own team fills in from the public `|switch|` lines, moves are added as they are used, and the opponent's preview team lands in `teampreview_opponent_team`. On 3 sample logs, from both sides, it gave **0 errors** after two fixes:

1. **Genders have to be uppercase.** `dragonite, m` raises `ShowdownException: Unmanaged request gender`. Uppercase the `m`/`f` token in the details field of `switch`, `drag`, `replace`, `detailschange` and `poke` lines.
2. **`|win|` isn't handled by `Battle`**, because poke-env's `Player` handles it. Read the winner ourselves: compare the `|win|` name with the `|player|` lines. `battle.won` came out wrong in testing, so don't rely on it.

Also drop the chat and UI lines before parsing.

The probe script is short and is worth turning into `pokebot/bc/replay.py` (see section 3).

# 2. Pipeline

```
HF parquet ──► filter (gen9ou, rating) ──► normalize log ──► replay per side
          ──► decision points ──► (obs, mask, action, outcome) shards ──► bc_train
```

## 2.1 Download and Filter: `scripts/bc/download.py`

- Download only `data/*.parquet` with `huggingface_hub.snapshot_download`, into `data/hf/` (git-ignored).
- Use a polars lazy scan to keep `gamemode == "gen9ou"`. Write one parquet per split to `data/raw/gen9ou_{train,test}.parquet` and print counts by `elo` and `month_year`.
- Remove duplicate `battle_id`s.
- Keep every rating at this stage. The cutoff is a training setting (see section 6).
- Validation split: carve it out of train **by battle**, with a hash of `battle_id` going to 2%. Keep the official `test` split untouched for final numbers.

## 2.2 Normalize: `pokebot/bc/replay.py`

- Drop lines that aren't battle events.
- Uppercase genders.
- Read `|player|` lines (names and ratings) and `|win|` (outcome, +1 or -1 for each side).
- Skip battles that end in a forfeit or timeout before turn 3, have no `|win|`, or end in a tie.

## 2.3 Hindsight Team Pass

Before replaying, scan the whole log once per side and collect for each of that side's Pokémon:

- moves used (excluding `[from]` calls such as Sleep Talk, Magic Bounce or Dancer), at most 4
- Tera type, if it Terastallized
- item and ability, if revealed

The player knew their own sets the whole time, so it's fair to fill these in from turn 1 for **our** side. Without this, training states would know far less about our own team than live states do. Don't do it for the opponent's side, where we only show what has been revealed so far.

## 2.4 Find Decision Points and Labels

Replay the log from one side's view, through poke-env, and take a snapshot just **before** each decision is carried out:

| Situation | Snapshot taken at | Label |
| --- | --- | --- |
| Normal turn | The `\|turn\|N` line (state at the start of the turn) | The side's first action in turn N: a `\|move\|pXa` with no `[from]`, which is a move, or a voluntary `\|switch\|pXa` with no `[from]`, which is a switch. A `\|-terastallize\|pXa` earlier in the same turn makes it the Tera version of the move. |
| Pivot (U-turn, Volt Switch, Flip Turn…) | Just before the `\|switch\|...\|[from] <move>` line | Switch, with a mask that allows switches only |
| Replacing a fainted Pokémon | Just before the replacement `\|switch\|` after `\|faint\|` (between `\|upkeep\|` and `\|turn\|`) | Switch, switches only |
| Team preview / lead | (skip for v1) | Lead choice could become a separate small head later |

**Skip the turn** (no example) when:

- the side has a `|cant|` line (sleep, paralysis, flinch, recharge)
- the Pokémon fainted before moving
- the move was Struggle, or was forced by a lock such as Outrage (`[from] lockedmove`). A choice-locked move is still a real choice (the player could have switched), so keep it
- a `[from]` move was the only action seen
- the label can't be put into our action space (e.g. a move that isn't in the hindsight 4-move set)

**Mask in replays (approximate):**

- moves: the active Pokémon's hindsight moveset
- Tera: allowed if this side hasn't Terastallized yet
- switches: team members that aren't fainted and aren't active

We ignore trapping, Taunt, Encore, Disable, choice locks and PP. The mask only has to contain the real action and roughly match what live play allows. At play time the true mask from `legal_action_mask()` is still used.

## 2.5 Write Shards: `scripts/bc/build_dataset.py`

- Run in parallel with `multiprocessing`, one battle per task.
- Write `data/bc/{split}/shard_XXXX.npz` with:

| Array | Shape | Notes |
| --- | --- | --- |
| `numeric` | (N, F) float32 | HP, boosts, flags, fractions… |
| `cat` | (N, C) int32 | species, move, item, ability and type ids, for embeddings |
| `mask` | (N, 14) bool | |
| `action` | (N,) int8 | |
| `outcome` | (N,) int8 | +1 win / -1 loss for the side whose view this is |
| `rating` | (N,) int16 | from the `\|player\|` line |
| `turn`, `battle_idx` | (N,) | for filtering and debugging |

- Log counts of skipped turns by reason. A sudden jump means a parser bug.
- Also save a `meta.json` with the encoder version, vocab hashes and source counts. Training refuses shards whose version doesn't match.

# 3. Code Changes Before Extraction

These are needed so the **same** encoder and action space work on replays and in live play.

## 3.1 Fixed Ordering: `pokebot/slots.py`

Both orderings currently depend on information replays don't have.

- **Moves:** sort the active Pokémon's moves **by move id**, instead of the order the server sent them. Replays never show server order; sorting works the same in both places.
- **Team:** sort our 6 Pokémon by **species id**, instead of `battle.team` order. The server reorders the team as you switch, and replays only give preview order.
- **Opponent team:** gen9ou has team preview, so all 6 opposing species are known from turn 0. Sort them by species id too, and fill each row as that Pokémon gets revealed.

## 3.2 Action Space: `pokebot/actions.py`

Change from 13 to **14 actions**: moves 0-3, moves + Tera 4-7, and **switch to team slot 8-13**, with the active Pokémon masked out. A switch action then always means the same Pokémon and matches its row in the features. This also fixes the bench-slot shift bug. Update `scripts/test_actions.py`.

## 3.3 Encoder v2: `pokebot/features.py`

Split the observation into **categorical ids**, which get learned embeddings, and **numeric values**.

| Group | Categorical | Numeric |
| --- | --- | --- |
| Each of 12 Pokémon (6 ours, 6 theirs, fixed order) | species, item, ability, Tera type, 4 move ids (ours from hindsight; theirs as revealed, 0 = unknown) | HP fraction, fainted, active, status one-hot, stat boosts (7 / 6 scaled to [-1, 1]), terastallized, "item known", "ability known" |
| Active Pokémon's moves (4) | move id, type | base power / 150, accuracy, priority, category one-hot, PP fraction (live only, set to 1 in replays) |
| Field | weather, terrain | turns remaining where known |
| Each side | | Stealth Rock, Spikes (0-3), Toxic Spikes (0-2), Sticky Web, Reflect, Light Screen, Aurora Veil, Tailwind, Tera used |
| Global | | turn / 100 (clipped) |

- **Vocab:** build ids from poke-env's `GenData.from_gen(9)` (pokedex, moves, items, abilities), not from the dataset, so ids stay stable. Id 0 = none, 1 = unknown. Save the vocab with checkpoints.
- **Features we can't get from replays** (exact HP, PP, EVs, the opponent's hidden sets) either stay out or are set to a neutral value in both places. A feature that is always present live and never in replays will teach the network something useless.

## 3.4 Model v2: `pokebot/model.py`

- Embedding tables: species 64, moves 32, items 16, abilities 16, types 8.
- Concatenate everything into a vector, then an MLP: 1024 → 512 → 256, LayerNorm, ReLU.
- Policy head: 14 logits. Value head: 1, tanh.
- `act()` stays as it is.
- Later, if accuracy plateaus: a small transformer over 12 Pokémon tokens + 1 field token. Set-based, and handles the "which Pokémon is which" problem better.

## 3.5 Feature Parity Test: `scripts/test_parity.py`

This is the most important safeguard.

1. Play a few battles on the local server and save the logs (poke-env's `save_replays`).
2. Re-encode every turn twice: once from the live `battle`, once by replaying the saved log through `pokebot/bc/replay.py`.
3. Assert they match exactly on everything except fields documented as replay-neutral.

If these differ, the BC model learns from inputs it never sees in live play.

# 4. Training: `scripts/bc_train.py`

| Setting | Starting value |
| --- | --- |
| Policy loss | Cross-entropy on masked logits (illegal = -inf) |
| Value loss | MSE between tanh value and outcome (±1), weight 0.5 |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, cosine decay, 1 epoch warmup of 1% steps |
| Batch | 1024 |
| Epochs | Until validation loss stops improving (early stopping, patience 2) |
| Rating filter | Train on 1400+; option to fine-tune a few epochs on 1600+ only |
| Data in memory | ~1-2M examples × a few hundred values fits in RAM; no streaming loader needed |
| Device | RTX 4070 (CUDA) |

- **Value labels are noisy** early in a game (turn 1 outcome is close to a coin flip). That's expected; it still gives PPO a much better starting point than random.
- **Checkpoints:** `checkpoints/bc/<run>/best.pt` holds model weights, config, encoder version and vocab. Git-ignored.
- **Logging:** TensorBoard or a CSV is enough. Log train and validation loss, accuracy, and value MSE every epoch.
- **Seeds:** fixed for reproducibility.

# 5. Evaluation

## Offline (validation split, then official test split)

- Top-1 and top-3 action accuracy, overall and split by **move / Tera / switch / forced switch**
- Accuracy split by rating bucket and by turn range
- Value: MSE, plus accuracy of sign(value) vs outcome, by turn range
- Baselines to beat: "most common action given the mask", and "highest base power legal move"

## Online (local server)

- Load the checkpoint into `PokeBotPlayer` (add `--checkpoint` to `run_demo.py`).
- 100 battles each against `RandomPlayer`, `MaxBasePowerPlayer` and `SimpleHeuristicsPlayer`, using `teams/sample_gen9ou.txt` (and later a few more OU teams so it doesn't overfit to one).
- Report win rate, greedy and sampled.
- **BC is done when** it clearly beats `SimpleHeuristicsPlayer`. That's the starting point for PPO.

# 6. Repository Changes

```
pokebot/
  bc/
    replay.py        normalize logs, replay through poke-env, hindsight team pass
    extract.py       decision points and labels
    dataset.py       load .npz shards into tensors
  slots.py           fixed ordering (3.1)
  actions.py         14 actions (3.2)
  features.py        encoder v2 + vocab (3.3)
  model.py           embeddings + MLP (3.4)
scripts/
  bc/download.py
  bc/build_dataset.py
  bc_train.py
  bc_eval.py
  test_parity.py
data/                git-ignored: hf/, raw/, bc/
checkpoints/         git-ignored
```

- **New dependencies:** `polars`, `pyarrow`, `huggingface_hub`, `tqdm`, optionally `tensorboard`.
- **Pin versions** in `requirements.txt` (currently none). The local venv runs Python 3.14 with poke-env 0.17.0 and torch 2.15.0, while the README says it was tested on 3.12. Pick one.
- Add `data/` and `checkpoints/` to `.gitignore`.

# 7. Milestones

| # | Step | Done when |
| --- | --- | --- |
| 1 | Fixed ordering + 14 actions (3.1, 3.2) | `test_actions.py` passes on gen9ou with the sample team. **Done** |
| 2 | Download + filter (2.1) | Real gen9ou counts by rating and month known. **Done** (section 1) |
| 3 | Replay + normalize (2.2, 2.3) | 1,000 random battles replay from both sides with 0 errors; failures logged by reason |
| 4 | Encoder v2 + parity test (3.3, 3.5) | Live and replayed encodings match on 20 local battles |
| 5 | Decision points + shards (2.4, 2.5) | Shards built; spot-check 20 battles by hand against the logs; skip rate < ~15% |
| 6 | Model v2 + `bc_train.py` (3.4, 4) | Training loss falls and validation accuracy beats both baselines |
| 7 | Evaluation (5) | Offline metrics table + win rates against the 3 bots |

Milestones 1 and 2 can be done in parallel.

# 8. Open Questions

- **Rating cutoff:** 1400+ (178K train battles) or 1600+ (68K, better play)? Both are now big enough to train on.
- **Months:** data runs to March 2025. Gen 9 OU's usage shifts with tier changes, so recent months may matter more.
- **Lead choice:** skip in v1, or add a team-preview head?
- **Edge cases to watch:** Zoroark-Hisui (Illusion makes the log lie about who's active), Ditto/Transform, Zamazenta's forme naming (`zamazenta-*` in preview), Ogerpon's Tera-locked types, Shed Tail and Baton Pass (switch actions that aren't `|switch|` from the player).
- **Teams in live play:** BC learns from thousands of human teams; evaluation uses one. Add a few more OU teams to `teams/`.
- **License:** none stated on the dataset; check before publishing anything trained on it.
