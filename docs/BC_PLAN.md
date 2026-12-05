# Behavior Cloning Plan

How we get from the demo (random weights) to a network pre-trained on human Gen 9 OU games, ready for PPO.

**Dataset:** [milkkarten/pokechamp](https://huggingface.co/datasets/milkkarten/pokechamp), from the PokéChamp paper (arXiv 2503.04094).

# Status (2026-12-03)

**Behavior cloning is done.** The chosen checkpoint, `checkpoints/bc/v3-preview/best.pt` (encoder v3), picks the human's action **62.7%** of the time on the test split (top-3: 92.2%) and beats `SimpleHeuristicsPlayer` **94.6%** of the time playing greedy. That meets the bar in section 5, so this is the starting point for PPO. Results are in section 10.

| # | Milestone | Status |
| --- | --- | --- |
| 1 | Fixed slot order + 14 actions | **Done.** `test_actions.py` passes on gen9ou and random battles |
| 2 | Download + filter | **Done.** 450K gen9ou train battles, counts in section 1 |
| 3 | Replay logs through poke-env | **Done.** 1 failure in 100K replayed sides |
| 4 | Encoder + network + parity test | **Done.** Now encoder v3 (team preview, 3.3). Live and replayed encodings match on 10,720 turns from 100 battles |
| 5 | Decision extraction + shards | **Done.** 11,078,810 train / 229,335 val / 1,248,221 test examples (1400+), 7.0% of decisions skipped, 0 label errors in 116,758 checked |
| 6 | Training (`bc_train.py`) | **Done.** About 18 minutes on an RTX 5070. Early stopping now watches the policy loss (section 4) |
| 7 | Evaluation (`bc_eval.py`, `bc_play.py`) | **Done.** Offline and online results in section 10 |
| 8 | Experiments | **Done.** 1600+ fine-tune, own-team hiding and team preview all came out even with the base run (section 10.3); team preview kept |

Section 9 says how to set up another machine.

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
          ──► extract.py: decisions + labels ──► build_dataset.py: .npz shards ──► bc_train.py
          ──► bc_eval.py (offline) / bc_play.py (online)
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

Known issues: a move aimed at a benched opponent that never came out (`|move|...|p1: name|[notarget]`) crashes poke-env from the opponent's side, once in 100K sides; poke-env would hit it live too. The full build also hit `IndexError on |cant|` on 12 of 353,116 train sides (not looked into yet). Failing sides are skipped and counted.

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

Speed: about 9,500 battles a minute on the Mac it was built on; **about 5 minutes** for 1400+ (all splits) on the 16-core Windows desktop. Compressed it's about 34 bytes per example: **337 MB** of train shards (56 files), 388 MB in all.

**Full build (1400+, encoder v3):**

| Split | Battles | Examples | Skipped |
| --- | --- | --- | --- |
| train | 177,816 | 11,078,810 | 7.0% |
| val | 3,640 | 229,335 | 7.0% |
| test | 20,190 | 1,248,221 | 7.0% |

Every battle in the dataset is a ladder battle (`rated` is true for all of them), so `--rated-only` changes nothing. `data/bc/gen9ou/` holds the v3 shards; the encoder v2 shards were kept in `data/bc/gen9ou_v2/`.

# 3. Encoder, Actions and Network (built)

## 3.1 Fixed Slot Order: `pokebot/slots.py`

Everything is ordered by information a spectator log also has:

- **Moves** sorted by move id (replays never show the server's order)
- **Our team** sorted by base species (the server reorders the team on every switch). Base species, so formes like Zamazenta-Crowned keep their slot
- **Opponent** sorted by base species from team preview; each slot shows the previewed species until that Pokémon comes out, then everything revealed about it (encoder v3)

## 3.2 Actions: `pokebot/actions.py`

**14 actions:** moves 0-3, moves + Tera 4-7, switch to team slot 8-13 (the active Pokémon's own switch is never legal). Switch *i* always means the Pokémon in feature row *i*.

## 3.3 Encoder v3: `pokebot/features.py`

`encode_battle(battle, forced_switch=None)` returns a dict of arrays (553 values). Names are integer ids for embeddings; everything else is floats scaled to about [-1, 1]. Column names: `POKEMON_CAT`, `POKEMON_NUM`, `MOVES_CAT`, `MOVE_NUM`, `FIELD_NUM`.

| Key | Shape | Contents |
| --- | --- | --- |
| `pokemon_cat` | (12, 8) | species, item, ability, Tera type, 4 move ids (sorted). Rows 0-5 ours, 6-11 theirs |
| `pokemon_num` | (12, 30) | HP %, fainted, active, present, revealed (v3), terastallized, item/ability/moves known, status one-hot, 7 boosts / 6, 8 volatile effects (Substitute, Leech Seed, Confusion, Taunt, Encore, Salt Cure, Yawn, Destiny Bond) |
| `moves_cat` | (4, 2) | our active Pokémon's move slots: move id, type |
| `moves_num` | (4, 10) | present, base power / 150, accuracy, priority / 5, category one-hot, PP fraction, type effectiveness against the opponent's active (log2 / 2), STAB |
| `field_num` | (49,) | weather, terrain and room one-hots, 10 side conditions per side (layers scaled), Tera used per side, Pokémon remaining per side, Perish count, turn / 100, forced switch |

- **Vocab:** `pokebot/data/vocab.json`, committed so ids never change under a trained network: 1,603 species, 956 moves, 589 items, 325 abilities, 22 types. Id 0 = none, 1 = unknown. Rebuild with `scripts/bc/build_vocab.py` only when starting fresh (it needs the Showdown server's built data).
- **HP** is the whole percentage a spectator sees, rounded with Showdown's exact arithmetic (`ceil(100 * hp / maxhp)`, 99 unless full).
- **`forced_switch`** comes from the server's request live; extraction passes it in for replays.
- **Own-team knowledge:** our item, ability and moves are complete live but partial in replays. Unknowns are id 1 with their `*_known` flag at 0.
- **Team preview (v3):** Gen 9 OU shows both players all 6 opposing species before turn 1, but no sets and no lead. An opponent that hasn't come out yet gets its previewed species (`slots.opponent_preview_slots`), unknown item/ability/Tera/moves, full HP, `present` 1 and `revealed` 0; in v2 those rows were all zeros, so the bot knew less than a human. Spectator logs have the preview (`|poke|` lines), so replays and live play see the same thing. On real ladder data all 6 opponent rows are filled from turn 1 and no previewed species is unknown to the vocab (formes hidden at preview, like `urshifu-*`, included). Without team preview (random battles) nothing changes.

## 3.4 Network: `pokebot/model.py`

- Embeddings: species 64, moves 32, items 16, abilities 16, types 8 (id 0 embeds to zeros).
- A shared Pokémon encoder (each of 12 → 128) and move encoder (each of 4 → 64), then a trunk MLP (1024 → 512 → 256) with LayerNorm.
- **The policy scores each candidate from its own vector:** move slot *i* (plain and Tera) from the trunk + that move's vector, switch *i* from the trunk + that Pokémon's vector. A replay's known moves can sit in different slots than live, and this way a move scores the same whichever slot it's in.
- Value head: 1, tanh. **2.83M parameters** (2,831,508 with encoder v3). `act()` and `PokeBotPlayer` use it.
- Accuracy has plateaued at about 62% with this network (section 10.3). Next, if BC is revisited: a small transformer over the 12 Pokémon tokens + 1 field token.

## 3.5 Parity Test: `scripts/test_parity.py`

1. Two players pick random legal actions on the local server, one with `teams/sample_gen9ou.txt`, one with `teams/weather_screens_gen9ou.txt` (weather, terrain, screens, Choice items, pivots). Each records its live encoding every turn.
2. The server saves each battle's full log (the start scripts turn on `logchallenges`). The test converts it to a spectator's view (exact HP → Showdown's percentages), lowercases it like the dataset, and replays it from each side.
3. Every feature must match exactly, except our own item, ability and moves (replay = live value or unknown; moves a subset).

**10,688 turns from 100 battles match** (v2, on the Mac); with encoder v3 on the Windows desktop, **10,720 turns from 100 battles match**. It caught two real bugs (fixed): HP rounding (`ratio * 100` vs Showdown's `100 * hp / maxhp` differ in floating point) and an item gained by Trick taken as the Pokémon's own. Forced-switch states aren't compared by this test; extraction's label check (2.3) covers them.

# 4. Training: `scripts/bc_train.py` (built)

| Setting | Value |
| --- | --- |
| Policy loss | Cross-entropy on masked logits (illegal = -inf) |
| Value loss | MSE between tanh value and outcome (±1), weight **0.1** (`--value-weight`; was 0.5, see below) |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, cosine decay, warmup 1% of steps |
| Batch | 1024 (about 105K examples a second on an RTX 5070, so ~1.8 minutes an epoch) |
| Epochs | Until validation **policy** loss stops improving (`--select-on policy_loss`, early stopping, patience 2). Runs stop after 9-10 epochs |
| Rating filter | Train on 1400+; option to fine-tune a few epochs on 1600+ only (filter on `elo`/`rating`) |
| Device | CUDA |

- **Data loading:** 11M examples at float16 is about 12 GB in RAM. Either stream shards (load a few, shuffle within them, convert to float32 per batch on the GPU), or load a subset (1600+ is about 4M examples, 4.5 GB). `pokebot/bc/dataset.py` should check `meta.json`'s `encoder_version` and `vocab_sha256` against the code and refuse a mismatch.
- **Own-team augmentation** (open question in section 8): an option to hide random known own moves/items/abilities (set id 1, `*_known` 0) while training.
- **Value labels are noisy** early in a game; expected.
- **Checkpoints:** `checkpoints/bc/<run>/best.pt` with weights, config, encoder version and vocab hash. Git-ignored.
- **Logging:** TensorBoard or CSV: train/val loss, accuracy, value MSE per epoch. Fixed seeds.

**As built:**

- `pokebot/bc/dataset.py`: `check_meta` refuses shards from another encoder version or vocab; `load_split` loads a whole split into RAM (31 GB on the GPU desktop holds 1400+ train, about 12 GB) with `Filters` (`min_elo`, `min_rating`, `rated_only`); `batches` shuffles across the whole split and pins and prefetches batches on a background thread; `hide_own_info` is the own-team augmentation (item, ability, and the moves of *benched* Pokémon; the active one's moves are left alone because the move slots, mask and label depend on them).
- `scripts/bc_train.py`: masked cross-entropy + 0.5 × value MSE, AdamW, linear warmup then cosine over `--epochs` (default 20), early stopping (patience 2), grad clip 1.0, bfloat16 autocast on CUDA. Each epoch prints val accuracy by kind, elo bucket and turn range, and value sign accuracy by turn range. Writes `checkpoints/bc/<run>/{best.pt,last.pt,log.csv,config.json}`. Options: `--min-elo`, `--min-rating`, `--rated-only`, `--hide-prob`, `--max-train`, `--init` (fine-tune), `--resume`.
- `pokebot/model.py`: `save_checkpoint` / `load_checkpoint` store and check the encoder version and vocab hash. `run_demo.py --checkpoint` plays with trained weights.
- **Vocab hash:** `vocab.sha256()` hashes the parsed tables, not the file bytes, because git checks `vocab.json` out with CRLF on Windows and a byte hash would differ between machines.

**The value head overfits early.** Every example of a battle shares its outcome, and the two teams nearly identify the battle, so the value head memorizes which teams won on train instead of learning who's ahead. In the first full run (value weight 0.5, early stopping on total val loss) val value MSE rose from 0.91 to 1.08 in epoch 1, past the 1.0 of always predicting 0, while the policy kept improving; early stopping would have ended the run at epoch 3 and kept epoch 0 (55.1% val accuracy). Fix: pick `best.pt` and stop on val **policy** loss (`--select-on`, default `policy_loss`) and weight the value loss by 0.1. The next run reached 62.3% and its value head got better too (MSE 0.81, sign 68.7%). PPO trains the value head again on the bot's own games anyway.

# 5. Evaluation (milestone 7, built)

## Offline: `scripts/bc_eval.py` (val, then the test split once)

- Top-1 and top-3 action accuracy, overall and split by **move / Tera / switch / forced switch**, by rating bucket and by turn range
- Value: MSE and accuracy of sign(value) vs outcome, by turn range
- Baselines, scored on the same examples: **random** (uniform over legal actions, as an expected value), **common** ("most common human action for this exact legal mask", counted on train) and **max_bp** ("highest base power legal move", as `MaxBasePowerPlayer`)
- Any number of checkpoints side by side; `--json` saves every metric. About 4 seconds on val

## Online: `scripts/bc_play.py` (local server)

- Plays every (our team, opponent team) pairing of the team files in `teams/` (4 teams, so 16 pairings), greedy and sampled, and reports win rates with 95% Wilson intervals and by our team. `--n-per-pair 7` gives 112 battles per opponent and mode, `14` gives 224. About 17 seconds per 112 battles against the bots
- Opponents: `RandomPlayer`, `MaxBasePowerPlayer`, `SimpleHeuristicsPlayer`, or another checkpoint (`--opponents path/to/best.pt`, both sides in the same mode). Head to head is the most sensitive comparison; the bots are near the ceiling. Checkpoints with different encoder versions can't play each other in one process
- `--save-replays` writes each battle as an HTML replay (Showdown's replay viewer, needs internet) next to the checkpoint
- Teams: the two original teams plus `bulky_offense_gen9ou.txt` and `balance_gen9ou.txt`, all checked with `pokemon-showdown validate-team gen9ou`
- **BC is done when** it clearly beats `SimpleHeuristicsPlayer`. That's the starting point for PPO. **Met** (section 10)

# 6. Repository

```
pokebot/
  bc/
    replay.py        clean logs, replay through poke-env, hindsight team pass
    extract.py       decisions, labels, replay mask
    dataset.py       load shards for training, own-team augmentation
  data/vocab.json    fixed embedding ids (committed)
  slots.py           fixed slot order
  actions.py         14 actions, legal mask, action -> order
  features.py        encoder v3 (team preview)
  vocab.py           id lookups
  model.py           network, act(), save/load_checkpoint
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
  bc_train.py          training (milestone 6)
  bc_eval.py           offline evaluation against baselines (milestone 7)
  bc_play.py           online evaluation against bots or checkpoints, HTML replays (milestone 7)
teams/               sample, weather_screens, bulky_offense, balance (all _gen9ou.txt)
data/                git-ignored: hf/, raw/, bc/gen9ou (v3 shards), bc/gen9ou_v2
checkpoints/         git-ignored: bc/<run>/{best.pt, last.pt, log.csv, config.json, eval_*.json, play.json}
```

# 7. Tests

| Command | Needs server | Checks |
| --- | --- | --- |
| `python scripts/check_env.py` | no | packages, GPU |
| `python scripts/test_actions.py` | yes | action mask and orders, fixed slots |
| `python scripts/test_parity.py` | yes (started by the start script, for battle logs) | live vs replayed encodings |
| `python scripts/bc/check_replay.py --n 1000` | no | logs replay with 0 errors |
| `python scripts/bc/spot_check.py --verify --n 2000` | no | every label matches the log |

All pass on the Windows desktop (2026-12-03): `test_actions` on gen9ou (273 orders) and random battles (96), `test_parity` 10,720 turns (encoder v3), `check_replay` 1,942 sides with 0 failures, `spot_check` 116,758 labels with 0 problems.

# 8. Open Questions

- ~~**Rating cutoff**~~ **Settled:** 1400+. Fine-tuning on 1600+ only came out even (section 10.3).
- ~~**Own-team knowledge gap**~~ **Settled for now:** (b), train as is. (c) `--hide-prob 0.25` came out even online (section 10.3). (a) wasn't tried.
- ~~**Unrated battles**~~ **Settled:** the dataset has none; every battle is a ladder battle.
- **Months:** data runs to March 2025; Gen 9 OU usage shifts with tier changes, so recent months may matter more.
- **Lead choice:** not learned in v1 (team preview order is random live).
- **Edge cases:** Ditto/Transform (moves the target hadn't revealed can't be labeled), Revival Blessing (a choice that isn't a switch, not learned), Ogerpon's Tera-locked types.
- ~~**Python version**~~ **Settled:** `requirements.txt` pins the versions this was built and trained with (Python 3.14, poke-env 0.17.0, torch 2.15.0, numpy 2.5.5, polars 2.2.0, huggingface_hub 2.5.0, tqdm 4.70.1). The GPU build of torch is cu132 (README setup step 6).
- **License:** still none stated on the dataset card (checked 2026-12-03); ask the authors or check the paper before publishing anything trained on it.
- **`IndexError on |cant|`:** 12 train sides fail with it (2.2); not looked into.

# 9. Setting Up Another Machine

Nothing in `data/` or `checkpoints/` is in git, so the data steps and training run again there. The vocab is committed, so ids match. Done this way on the Windows desktop (RTX 5070, 16 cores, 31 GB RAM) on 2026-12-03.

1. Get the code and set up the venv as in the README (`pip install -r requirements.txt`, then the CUDA build of torch with `--force-reinstall`). `python scripts/check_env.py` should show the GPU.
2. Start the server once (`.\scripts\start_server.ps1` on Windows). It's needed for the tests and `bc_play.py`, not for building data or training. Check `pokemon-showdown\config\config.js` has `exports.logchallenges = true;` (the Windows script does this; checked).
3. Run the tests in section 7. `test_parity.py` is the one that matters most on a new machine.
4. `python scripts/bc/download.py --delete-shards` (about 5 minutes, 813 MB kept).
5. `python scripts/bc/build_dataset.py` (about 5 minutes on 16 cores). Check the printed skip rate is under ~10% and `side_failures` is tiny. To try things fast first: `--max-battles 2000 --out data/bc/sample`.
6. `python scripts/bc_train.py --run <name>` (about 18 minutes), then `bc_eval.py` and `bc_play.py` (section 5).

**Keep the repo out of OneDrive (or any folder that syncs).** On the desktop the repo sat in a OneDrive folder, and three installs came out cut off partway: torch (`No module named 'torch.torch_version'`), the server's esbuild (`spawn EFTYPE`, an 0.8 MB `esbuild.exe` instead of 10 MB) and source-map (`Cannot find module`). Reinstalling fixed each (torch with pip, the server with `rm -rf node_modules && npm ci`).

# 10. Results (2026-12-03)

## 10.1 Offline: test split, chosen checkpoint `v3-preview`

Scored once, after all choices were made on val (val gave 62.3% / 92.0%).

| Test (1,248,221 examples) | random | common | max_bp | **v3-preview** |
| --- | --- | --- | --- | --- |
| **Top-1** | 18.5% | 35.2% | 35.3% | **62.7%** |
| **Top-3** | 49.8% | 76.8% | 76.2% | **92.2%** |
| Move | 15.4% | 46.4% | 46.8% | 71.8% |
| Tera | 14.3% | 0.0% | 0.0% | 27.4% |
| Switch (voluntary) | 14.0% | 0.7% | 0.8% | 36.8% |
| Forced switch | 35.4% | 36.2% | 35.4% | 61.9% |
| Policy loss / value MSE / value sign | | | | 0.984 / 0.800 / 69.3% |

- The baselines almost never Tera or switch voluntarily; most of the network's lead comes from those decisions
- Hardest on val: turns 31+ (55.4%) and 1800+ games (60.4%). Value sign accuracy climbs from 62.9% on turns 1-5 to 72.9% on turns 16-30

## 10.2 Online: `v3-preview` against poke-env's bots

224 battles per row (4 teams x 4 opponent teams x 14), 95% intervals in brackets.

| Opponent | Greedy | Sampled |
| --- | --- | --- |
| `MaxBasePowerPlayer` | **97.3%** [94-99%] | 85.3% [80-89%] |
| `SimpleHeuristicsPlayer` | **94.6%** [91-97%] | 71.0% [65-77%] |

(The base v2 run also won 100% greedy / 98.2% sampled against `RandomPlayer` over 112 battles each.) Greedy is much stronger than sampled; sampling sometimes picks the unlikely actions the network rightly rates low. The weather/screens team is the weakest for the bot (88% greedy, 50% sampled against the heuristic bot), since it relies on setup sequences.

## 10.3 Experiments

All on 1400+, compared with the base run `bc1400-v2` (encoder v2, value weight 0.1, policy-loss selection). Head to head is greedy / sampled, 224 battles each; 50% means even.

| Run | Change | Val top-1 | vs `bc1400-v2` head to head | vs heuristic, greedy / sampled | Verdict |
| --- | --- | --- | --- | --- | --- |
| `bc1400-v1` | value weight 0.5, total-loss selection (stopped after 2 epochs) | 55.1% | 23% (v2 won 37 of 48) | - | Worse (section 4) |
| **`bc1400-v2`** | base | 62.3% | - | 92.9% / 71.4% (112 each) | Base |
| `ft1600` | v2 fine-tuned on 1600+ only, lr 1e-4 (best at its first epoch) | 62.4% | 49.6% / 56.2% | 94.6% / 74.1% | Even |
| `hide025` | `--hide-prob 0.25` (own-team hiding) | 62.3% | 48.2% / 51.3% | 93.3% / 72.8% | Even |
| `rated` | `--rated-only` | - | - | - | No-op: every battle is rated |
| **`v3-preview`** | encoder v3 (team preview) | 62.3% | can't play v2 (different encoder) | 94.6% / 71.0% | Even; **kept** |

- `ft1600` overfits right away: the base run already trained on those games for 7 epochs
- `v3-preview` led v2 on switches and Tera for several epochs mid-training, but it evened out by the best checkpoint. It's kept because it sees exactly what a human player sees, and the information may matter more in PPO
- **BC has plateaued** at about 62% imitation and about 94% greedy against the heuristic bot with this network. The next gains should come from PPO (or a bigger network), not more BC settings
