# BC model: `bc-best` (seed 0 of 3)

Behavior-cloning policy/value network for Gen 9 OU, trained on 11.1M decisions from human ladder games rated 1400+ (encoder v3, 2.83M parameters). This is the starting checkpoint for PPO.

```python
from pokebot.model import load_checkpoint
net, state = load_checkpoint("models/bc/bc-best/best.pt", "cuda")
```

| File | Contents |
| --- | --- |
| `best.pt` | Weights (epoch 7), encoder version, vocab hash, training config, val metrics |
| `config.json` | Training arguments |
| `log.csv` | Per-epoch train and val metrics |
| `selection.json` | Full val metrics for all three seeds, and which one was chosen |
| `eval_test.json` | Full test metrics for the chosen model and the baselines |

## Data splits

| Split | Battles | Decisions | Source | Used for |
| --- | ---: | ---: | --- | --- |
| Train | 177,816 | 11,078,810 | Dataset train split, minus val | Gradient updates |
| Val | 3,640 | 229,335 | 2% of train battles, by MD5 of battle ID | Best epoch, early stopping, **choosing the seed** |
| Test | 20,190 | 1,248,221 | Dataset's separate held-out test split | One final score of the chosen model only |

Splits are by battle, so both sides of a game land in the same split.

## Seed selection (validation split)

Three runs with identical settings, differing only in seed (weight init, shuffling). Each run keeps the epoch with the lowest val policy loss. The seed with the lowest val policy loss across runs is chosen. The test split was not looked at until the choice was made.

| Run | Best epoch | Val policy loss | Val top-1 | Val top-3 | Val value sign |
| --- | ---: | ---: | ---: | ---: | ---: |
| **seed 0 (chosen)** | 7 | **0.9917** | 62.31% | 92.01% | 68.86% |
| seed 1 | 6 | 0.9923 | 62.39% | 91.96% | 69.16% |
| seed 2 | 6 | 0.9919 | 62.23% | 91.98% | 68.98% |
| Mean ± std | | 0.9920 ± 0.0003 | 62.31% ± 0.08 | | |

The seeds are effectively tied; results are stable across seeds.

Val top-1 by decision type:

| Run | Move | Tera | Switch | Forced switch |
| --- | ---: | ---: | ---: | ---: |
| seed 0 | 71.45% | 27.34% | 36.19% | 61.76% |
| seed 1 | 71.23% | 26.38% | 37.49% | 61.79% |
| seed 2 | 71.10% | 27.77% | 36.63% | 62.05% |

## Test split (chosen model only, 1,248,221 decisions)

| Metric | Random legal | Most common | Max base power | **bc-best** |
| --- | ---: | ---: | ---: | ---: |
| Top-1, all | 18.45% | 35.20% | 35.30% | **62.63%** |
| Top-3, all | 49.85% | 76.84% | 76.19% | **92.17%** |
| Top-1, move | 15.42% | 46.43% | 46.79% | **71.72%** |
| Top-1, tera | 14.26% | 0.00% | 0.00% | **27.47%** |
| Top-1, switch | 14.00% | 0.74% | 0.79% | **36.92%** |
| Top-1, forced switch | 35.45% | 36.19% | 35.36% | **61.97%** |
| Top-1, elo 1400-1599 | 18.69% | 35.67% | 35.75% | **62.86%** |
| Top-1, elo 1600-1799 | 18.23% | 34.77% | 34.91% | **62.62%** |
| Top-1, elo 1800+ | 17.57% | 33.47% | 33.52% | **61.03%** |
| Top-1, turns 1-5 | 12.55% | 34.53% | 34.22% | **63.84%** |
| Top-1, turns 6-15 | 16.17% | 34.68% | 34.80% | **62.79%** |
| Top-1, turns 16-30 | 23.15% | 37.81% | 38.00% | **64.31%** |
| Top-1, turns 31+ | 20.51% | 31.07% | 31.41% | **56.58%** |

Value head on test: MSE 0.801, sign of predicted outcome correct 69.3% (63.0% in turns 1-5, rising to 71.9% after turn 30). Policy loss 0.985.

Baselines: *random legal* is the expected accuracy of a uniform pick among legal actions; *most common* is the most frequent human action on train for the same set of legal actions; *max base power* picks the strongest legal move.

## Training

From `log.csv` (seed 0). Early stopping with patience 2 ended the run after epoch 9; epoch 7 is kept.

| Epoch | Train loss | Train acc | Val policy loss | Val acc | Val top-3 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.3273 | 51.38% | 1.1248 | 56.95% | 89.32% |
| 1 | 1.1514 | 58.90% | 1.0517 | 59.92% | 90.89% |
| 2 | 1.0971 | 60.98% | 1.0263 | 60.88% | 91.34% |
| 3 | 1.0641 | 62.18% | 1.0076 | 61.70% | 91.65% |
| 4 | 1.0392 | 63.09% | 0.9982 | 61.96% | 91.79% |
| 5 | 1.0181 | 63.83% | 0.9951 | 62.17% | 91.91% |
| 6 | 0.9994 | 64.49% | 0.9924 | 62.26% | 91.97% |
| **7** | 0.9821 | 65.12% | **0.9917** | 62.30% | 92.01% |
| 8 | 0.9658 | 65.71% | 0.9938 | 62.36% | 91.95% |
| 9 | 0.9499 | 66.27% | 0.9976 | 62.18% | 92.00% |

Settings: AdamW, lr 3e-4 with 1% warmup and cosine decay over 20 epochs, weight decay 1e-4, batch 1024, bfloat16, grad clip 1.0, loss = masked cross-entropy + 0.1 × value MSE. About 18 minutes per run on an RTX 5070.

## Reproduce

```
python scripts/bc_seeds.py --prefix v3-seed --seeds 0 1 2
```

Trains each seed (`scripts/bc_train.py`), scores all of them on val, picks the winner, scores only the winner on test (`scripts/bc_eval.py --split test`), and exports it here. GPU nondeterminism means retrained numbers can differ slightly in the last decimal places.
