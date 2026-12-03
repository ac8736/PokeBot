# Behavior Cloning Plan

How we get from the demo (random weights) to a network pre-trained on human Gen 9 OU games, ready for PPO.

**Dataset:** [milkkarten/pokechamp](https://huggingface.co/datasets/milkkarten/pokechamp), from the PokéChamp paper (arXiv 2503.04094).

# Status (2026-12-02)

| # | Milestone | Status |
| --- | --- | --- |
| 1 | Fixed slot order + 14 actions | **Done.** `test_actions.py` passes on gen9ou and random battles |
| 2 | Download + filter | **Done.** 450K gen9ou train battles, counts in section 1 |
| 3 | Replay logs through poke-env | **Done.** 1 failure in 100K replayed sides |
| 4 | Encoder v2 + network v2 + parity test | **Done.** Live and replayed encodings match on 10,688 turns from 100 battles |
| 5 | Decision extraction + shards | **Code done and verified, full build not run yet.** A 2,000-battle sample: 126,689 examples, 6.9% of decisions skipped, 0 label errors in 116,758 checked. The full build was stopped to move to the GPU machine; run it there (section 9) |
| 6 | Training script (`bc_train.py`) | Next |
| 7 | Evaluation | After 6 |

Section 9 says how to continue on another machine.

# 1. The Data

Checked against the Hugging Face API and real `gen9ou` rows; logs replayed through poke-env 0.17.0.

## Layout

| Item | Value |
| --- | --- |
| Files | Parquet, 37 train shards and 5 test shards. About 5.6 GB to download, 20 GB uncompressed |
| Rows | 1,916,868 train and 213,356 test (all formats) |
| Columns | `text` (full Showdown log), `gamemode`, `elo` (bucket), `month_year`, `battle_id` |
| `elo` buckets | `1000-1199`, `1200-1399`, `1400-1599`, `1600-1799`, `1800+` |
| License | None stated on the card |

## Gen 9 OU Counts

From `scripts/bc/download.py` (all 42 shards). No battle appeared twice.

| `elo` | Train | Val | Test |
| --- | --- | --- | --- |
| 1000-1199 | 137,890 | 2,868 | 15,619 |
| 1200-1399 | 133,769 | 2,802 | 15,364 |
| 1400-1599 | 110,176 | 2,222 | 12,547 |
| 1600-1799 | 55,413 | 1,187 | 6,199 |
| 1800+ | 12,706 | 240 | 1,485 |
| **Total** | **449,954** | **9,319** | **51,214** |

- **1600+:** 68,119 train battles. **1400+:** 178,295.
- Months run from December 2023 to March 2025, almost all from June 2024 on (30-55K a month).
- The filtered battles take 813 MB in `data/raw/gen9ou/`.
- A battle gives about **63 training examples** (both sides together), so 1400+ train is about 11M examples and 1600+ about 4M.

## Log Format

The logs are **spectator logs**: no `|request|` lines, so no private info (full movesets, items, PP, the legal choices the server offered). They do have:

- `|player|p1|<name>|<avatar>|<rating>`: usernames and ladder ratings
- `|poke|p1|<species>, <gender>|`: team preview, **all 6 species of both teams**
- `|switch|`, `|move|`, `|-terastallize|`, `|cant|`, `|faint|`, `|turn|`, `|upkeep|`, `|win|`
- HP in whole percent (`66/100`, `0 fnt`, `29/100 par`)
- Pivot switches and called moves carry their source: `|switch|...|[from] u-turn`, `|move|...|[from] sleep talk`, `|move|...|[from]lockedmove`
- Chat and UI noise: `|j|`, `|l|`, `|c|`, `|badge|`, `|uhtml|`, `|inactive|`, `|t:|`

**The whole log is lowercased**, including species, moves, nicknames and genders (`dragonite, m`).

# 2. Pipeline (built)

```
HF parquet ──► download.py: keep gen9ou ──► replay.py: clean log, replay per side
          ──► extract.py: decisions + labels ──► build_dataset.py: .npz shards ──► bc_train (next)
```

## 2.1 Download and Filter: `scripts/bc/download.py`

- Downloads one shard at a time and keeps `gamemode == "gen9ou"`, every rating.
- Writes `data/raw/gen9ou/{train,val,test}/part-XXXXX.parquet` and `summary.json`.
- **val** is 2% of train, picked by an md5 hash of `battle_id`, so every machine gets the same split. **test** is the dataset's own test split; any battle in both is dropped from train.
- About 10 minutes. `--delete-shards` frees each downloaded shard after filtering.

## 2.2 Replay: `pokebot/bc/replay.py`

Rebuilds each battle from either player's side with poke-env's `Battle.parse_message`, with no server. `scripts/bc/check_replay.py` replays sample battles and reports failures by reason. On the **whole test split** (100,380 sides) there was **1 failure**, at 1.5 ms per side. Fixes it took:

| Problem | Fix |
| --- | --- |
| Lowercase genders and levels (`dragonite, m`, `carbink, l1`) raise `ShowdownException` | Uppercase them in the details field |
| poke-env compares some effect names case-sensitively (`[from] ability: Frisk`, `Sleep Talk`, `Magic Bounce`, `Trace`, `Trick`, `Neutralizing Gas`, `Mimic`, `Skill Swap`…). Lowercase crashes on Frisk/Magician and quietly mis-tracks the rest | Restore proper names from poke-env's move and ability tables, only in `[from]` tags, `move:`/`ability:` values, `-ability` names and Mimic. Restoring everywhere breaks other parsers (`Sunny Day` isn't a weather, `sunnyday` is) |
| `\|win\|`, `\|error\|`, `\|bigerror\|`, `\|showteam\|` and chat/UI lines aren't handled by `Battle` | Drop them; read the winner ourselves |
| A replay only adds our Pokémon as they switch in, so team slots would change mid-battle | Create all 6 from team preview at the start (at full HP), as a live battle's first `\|request\|` does |
| poke-env's fuzzy nickname matching mixes up Porygon and Porygon-Z | Create our team under each Pokémon's real identifier (`p1: nickname`) |
| An Illusion that's never broken logs Zoroark's moves under another Pokémon's name, with no trace in the log | Skip any side with Zoroark or Zorua in its preview (1.6% of sides) |
| Duplicate species (no species clause) or two Pokémon under one nickname | Skip the battle (very rare) |

Known issue: a move aimed at a benched opponent that never came out (`|move|...|p1: name|[notarget]`) crashes poke-env from the opponent's side, once in 100K sides. poke-env would hit it live too. Failing sides are skipped and counted.

**Hindsight team pass** (`collect_team_info`): for our side, everything each Pokémon revealed over the whole battle (moves without a `[from]` tag, item, ability, Tera type) is filled in from turn 0, since the player knew their own sets. Items that change hands are handled: the item the opponent receives from us by Trick, Switcheroo, Thief and so on is our original, and anything we show after receiving one isn't. Even so, only **8.5%** of our Pokémon reveal all 4 moves, 15% none, 43% their item and 23% their ability (see section 8).

## 2.3 Decisions and Labels: `pokebot/bc/extract.py`

`find_decisions` reads the log alone; `extract_side` replays it and encodes the battle at each decision.

| Situation | Snapshot | Label |
| --- | --- | --- |
| Start of turn N | right after `\|turn\|N` | the side's first action in turn N: a `\|move\|` with no `[from]` tag (Tera if it Terastallized this turn), or a switch made before any move of the turn (switches always go first) |
| Forced switch (faint, U-turn, Flip Turn, Eject Button…) | right before the `\|switch\|` | the Pokémon switched in; mask allows switches only |

Leads (team preview) and switches the opponent forces (`|drag|`: Roar, Whirlwind, Dragon Tail, Red Card) aren't decisions.

**Skipped and counted:** `cant` (sleep, paralysis, flinch, recharge), `no_action` (nothing visible, mostly fainting before moving), `locked` (Outrage, Thrash, second turn of a charge move: `[from]lockedmove`), `struggle`, `unknown_label` (move not in the hindsight set, almost always a transformed Ditto), `not_in_mask`.

**Replay mask (approximate):** the active Pokémon's known moves, Tera if this side hasn't used it, switches to any living benched Pokémon. It ignores trapping, Taunt, Encore, Disable, choice locks and PP. Live play still uses the exact `legal_action_mask()`.

**Results on 2,000 val battles (1400+):**

| | Count |
| --- | --- |
| Examples | 126,689: move 79,761, Tera 2,926, switch 23,401, forced switch 20,601 |
| Decisions skipped | 9,378 (**6.9%**): no_action 7,761 (incl. ~140 locked moves, now counted separately), cant 1,568, struggle 25, unknown_label 24, not_in_mask 0 |
| Labels verified against the log | **116,758, 0 problems** (`spot_check.py --verify`: each move label is the next move used, Tera exactly when it happened; each switch label the Pokémon that came in) |
| Read by hand | several full battles, incl. pivots, faint replacements, charge moves and Tera: all decisions right |

## 2.4 Shards: `scripts/bc/build_dataset.py`

Runs on all cores, keeps `--min-elo` and up (default 1400; ratings are stored so training can raise it), writes `data/bc/gen9ou/{split}/shard-XXXXX.npz` (about 200K examples each) and `meta.json` (encoder version, vocab hash, column names, counts and skips per split).

| Array | Type | Shape per example |
| --- | --- | --- |
| `pokemon_cat`, `moves_cat` | int16 | (12, 8), (4, 2) |
| `pokemon_num`, `moves_num`, `field_num` | float16 | (12, 29), (4, 10), (49,) |
| `mask` | bool | (14,) |
| `action` | int8 | label |
| `kind` | int8 | index into `KINDS`: move, tera, switch, forced_switch |
| `outcome` | int8 | +1 if this side won, -1 if it lost |
| `rating`, `elo`, `rated` | int16, int8, bool | side's rating (-1 unknown), elo bucket index, ladder battle |
| `role`, `turn`, `battle` | int8, int16, int32 | `battle` indexes the shard's `battle_ids` |

Speed: about 9,500 battles a minute on the Mac it was built on, so **about 20 minutes** for 1400+ (all splits). Compressed it's about 34 bytes per example, so **about 400 MB** for 11M examples.

# 3. Encoder, Actions and Network (built)

## 3.1 Fixed Slot Order: `pokebot/slots.py`

Everything is ordered by information a spectator log also has:

- **Moves** sorted by move id (replays never show the server's order)
- **Our team** sorted by base species (the server reorders the team on every switch). Base species, so formes like Zamazenta-Crowned keep their slot
- **Opponent** sorted by base species from team preview; each slot fills when that Pokémon is revealed

## 3.2 Actions: `pokebot/actions.py`

**14 actions:** moves 0-3, moves + Tera 4-7, switch to team slot 8-13 (the active Pokémon's own switch is never legal). Switch *i* always means the Pokémon in feature row *i*.

## 3.3 Encoder v2: `pokebot/features.py`

`encode_battle(battle, forced_switch=None)` returns a dict of arrays (541 values). Names are integer ids for embeddings; everything else is floats scaled to about [-1, 1]. Column names: `POKEMON_CAT`, `POKEMON_NUM`, `MOVES_CAT`, `MOVE_NUM`, `FIELD_NUM`.

| Key | Shape | Contents |
| --- | --- | --- |
| `pokemon_cat` | (12, 8) | species, item, ability, Tera type, 4 move ids (sorted). Rows 0-5 ours, 6-11 theirs |
| `pokemon_num` | (12, 29) | HP %, fainted, active, present, terastallized, item/ability/moves known, status one-hot, 7 boosts / 6, 8 volatile effects (Substitute, Leech Seed, Confusion, Taunt, Encore, Salt Cure, Yawn, Destiny Bond) |
| `moves_cat` | (4, 2) | our active Pokémon's move slots: move id, type |
| `moves_num` | (4, 10) | present, base power / 150, accuracy, priority / 5, category one-hot, PP fraction, type effectiveness against the opponent's active (log2 / 2), STAB |
| `field_num` | (49,) | weather, terrain and room one-hots, 10 side conditions per side (layers scaled), Tera used per side, Pokémon remaining per side, Perish count, turn / 100, forced switch |

- **Vocab:** `pokebot/data/vocab.json`, committed so ids never change under a trained network: 1,603 species, 956 moves, 589 items, 325 abilities, 22 types. Id 0 = none, 1 = unknown. Rebuild with `scripts/bc/build_vocab.py` only when starting fresh (it needs the Showdown server's built data).
- **HP** is the whole percentage a spectator sees, rounded with Showdown's exact arithmetic (`ceil(100 * hp / maxhp)`, 99 unless full).
- **`forced_switch`** comes from the server's request live; extraction passes it in for replays.
- **Own-team knowledge:** our item, ability and moves are complete live but partial in replays. Unknowns are id 1 with their `*_known` flag at 0.

## 3.4 Network v2: `pokebot/model.py`

- Embeddings: species 64, moves 32, items 16, abilities 16, types 8 (id 0 embeds to zeros).
- A shared Pokémon encoder (each of 12 → 128) and move encoder (each of 4 → 64), then a trunk MLP (1024 → 512 → 256) with LayerNorm.
- **The policy scores each candidate from its own vector:** move slot *i* (plain and Tera) from the trunk + that move's vector, switch *i* from the trunk + that Pokémon's vector. A replay's known moves can sit in different slots than live, and this way a move scores the same whichever slot it's in.
- Value head: 1, tanh. **2.8M parameters.** `act()` and `PokeBotPlayer` use it already (with random weights).
- Later, if accuracy plateaus: a small transformer over the 12 Pokémon tokens + 1 field token.

## 3.5 Parity Test: `scripts/test_parity.py`

1. Two players pick random legal actions on the local server, one with `teams/sample_gen9ou.txt`, one with `teams/weather_screens_gen9ou.txt` (weather, terrain, screens, Choice items, pivots). Each records its live encoding every turn.
2. The server saves each battle's full log (the start scripts turn on `logchallenges`). The test converts it to a spectator's view (exact HP → Showdown's percentages), lowercases it like the dataset, and replays it from each side.
3. Every feature must match exactly, except our own item, ability and moves (replay = live value or unknown; moves a subset).

**10,688 turns from 100 battles match.** It caught two real bugs (fixed): HP rounding (`ratio * 100` vs Showdown's `100 * hp / maxhp` differ in floating point) and an item gained by Trick taken as the Pokémon's own. Forced-switch states aren't compared by this test; extraction's label check (2.3) covers them.

# 4. Training: `scripts/bc_train.py` (next)

| Setting | Starting value |
| --- | --- |
| Policy loss | Cross-entropy on masked logits (illegal = -inf) |
| Value loss | MSE between tanh value and outcome (±1), weight 0.5 |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, cosine decay, warmup 1% of steps |
| Batch | 1024 (try larger on the GPU) |
| Epochs | Until validation loss stops improving (early stopping, patience 2) |
| Rating filter | Train on 1400+; option to fine-tune a few epochs on 1600+ only (filter on `elo`/`rating`) |
| Device | CUDA |

- **Data loading:** 11M examples at float16 is about 12 GB in RAM. Either stream shards (load a few, shuffle within them, convert to float32 per batch on the GPU), or load a subset (1600+ is about 4M examples, 4.5 GB). `pokebot/bc/dataset.py` should check `meta.json`'s `encoder_version` and `vocab_sha256` against the code and refuse a mismatch.
- **Own-team augmentation** (open question in section 8): an option to hide random known own moves/items/abilities (set id 1, `*_known` 0) while training.
- **Value labels are noisy** early in a game; expected.
- **Checkpoints:** `checkpoints/bc/<run>/best.pt` with weights, config, encoder version and vocab hash. Git-ignored.
- **Logging:** TensorBoard or CSV: train/val loss, accuracy, value MSE per epoch. Fixed seeds.

# 5. Evaluation (milestone 7)

## Offline (val, then the test split once)

- Top-1 and top-3 action accuracy, overall and split by **move / Tera / switch / forced switch**, by rating bucket and by turn range
- Value: MSE and accuracy of sign(value) vs outcome, by turn range
- Baselines to beat: "most common action given the mask", and "highest base power legal move"

## Online (local server)

- Load the checkpoint into `PokeBotPlayer` (add `--checkpoint` to `run_demo.py`).
- 100 battles each against `RandomPlayer`, `MaxBasePowerPlayer` and `SimpleHeuristicsPlayer`, with both teams in `teams/` (add more).
- Win rate, greedy and sampled.
- **BC is done when** it clearly beats `SimpleHeuristicsPlayer`. That's the starting point for PPO.

# 6. Repository

```
pokebot/
  bc/
    replay.py        clean logs, replay through poke-env, hindsight team pass
    extract.py       decisions, labels, replay mask
    dataset.py       (next) load shards for training
  data/vocab.json    fixed embedding ids (committed)
  slots.py           fixed slot order
  actions.py         14 actions, legal mask, action -> order
  features.py        encoder v2
  vocab.py           id lookups
  model.py           network v2, act()
  player.py          PokeBotPlayer
  teams.py           load_team, default teams
scripts/
  bc/download.py       download + filter (milestone 2)
  bc/check_replay.py   replay sample battles, failures by reason (milestone 3)
  bc/build_vocab.py    rebuild vocab.json (only when starting fresh)
  bc/build_dataset.py  build shards (milestone 5)
  bc/spot_check.py     show decisions next to the log; --verify checks every label
  test_actions.py      action space against the server
  test_parity.py       live vs replayed encodings
  bc_train.py, bc_eval.py   (next)
teams/               sample_gen9ou.txt, weather_screens_gen9ou.txt
data/                git-ignored: hf/, raw/, bc/
checkpoints/         git-ignored
```

# 7. Tests

| Command | Needs server | Checks |
| --- | --- | --- |
| `python scripts/check_env.py` | no | packages, GPU |
| `python scripts/test_actions.py` | yes | action mask and orders, fixed slots |
| `python scripts/test_parity.py` | yes (started by the start script, for battle logs) | live vs replayed encodings |
| `python scripts/bc/check_replay.py --n 1000` | no | logs replay with 0 errors |
| `python scripts/bc/spot_check.py --verify --n 2000` | no | every label matches the log |

# 8. Open Questions

- **Rating cutoff:** 1400+ (178K train battles, ~11M examples) or 1600+ (68K, ~4M, better play)? Shards keep ratings, so this is a training option.
- **Own-team knowledge gap:** replays only know what our Pokémon revealed (all 4 moves for 8.5% of them); live play knows everything. Options: (a) live, only show what has been revealed so far; (b) train as is and accept the shift; (c) hide random known info during training. The encoder and policy head support all three; compare by online win rate in milestone 7.
- **Unrated battles:** shards have `rated`. Challenges include joke teams; consider filtering in training.
- **Months:** data runs to March 2025; Gen 9 OU usage shifts with tier changes, so recent months may matter more.
- **Lead choice:** not learned in v1 (team preview order is random live).
- **Edge cases:** Ditto/Transform (moves the target hadn't revealed can't be labeled), Revival Blessing (a choice that isn't a switch, not learned), Ogerpon's Tera-locked types.
- **Python version:** this was built on Python 3.14 (poke-env 0.17.0, torch 2.15.0, polars 2.2.0); the README says tested on 3.12, and `requirements.txt` has no pins. Pin versions once the GPU machine works.
- **License:** none stated on the dataset; check before publishing anything trained on it.

# 9. Continuing on Another Machine (e.g. the GPU desktop)

Nothing in `data/` is in git, so the data steps run again there. The vocab is committed, so ids match.

1. Get the code: `git fetch` and `git checkout bc-setup` (after this machine's work is committed and pushed).
2. Set up the venv as in the README (`pip install -r requirements.txt`, then the CUDA build of torch). `python scripts/check_env.py` should show the GPU.
3. Start the server once (`.\scripts\start_server.ps1` on Windows). It's needed for the tests, not for building data or training. The PowerShell change that turns on battle logs hasn't been run on Windows yet; check `pokemon-showdown\config\config.js` has `exports.logchallenges = true;`.
4. Run the tests in section 7. `test_parity.py` is the one that matters most on a new machine.
5. `python scripts/bc/download.py --delete-shards` (about 10 minutes, 813 MB kept).
6. `python scripts/bc/build_dataset.py` (about 20 minutes on 8 cores, about 400 MB). Check the printed skip rate is under ~10% and `side_failures` is tiny. To try things fast first: `--max-battles 2000 --out data/bc/sample`.
7. Milestone 6: write `pokebot/bc/dataset.py` and `scripts/bc_train.py` (section 4).
