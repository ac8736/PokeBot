# PokeBot results

Generated 2026-12-14T16:17:42 by `scripts/eval_matrix.py` from `results/2026-12-13` (evaluation started 2026-12-13T16:35:15 at commit `4389107`; report at commit `1ce2a4e`).

Teams: held-out = sun, hazard_stack, bulky_setup, sticky_webs; train = balance, bulky_offense, sample, weather_screens, hyper_offense, stall, sand, volt_turn. Battles per team pair: held-out 25, train 7, Elo 13, cost 4.

Win rates count ties as not won. Each cell: win rate, 95% Wilson interval in brackets, and n = battles. Recipe rows with several seeds show mean ± sample std across seeds, the Wilson interval of all their battles pooled, the number of seeds and the total battles.

## 1. Held-out teams, greedy (slide 12)

| Agent | Random | Max base power | Heuristic | PokéChamp |
|---|---|---|---|---|
| PPO from scratch | 91.8% ± 2.9 (pooled [90.1, 93.2]; 3 seeds, n=1200) | 47.7% ± 1.6 (pooled [44.9, 50.5]; 3 seeds, n=1200) | 17.8% ± 6.4 (pooled [15.8, 20.1]; 3 seeds, n=1200) | not run |
| BC only | 99.8% [98.6, 100.0], n=400 | 93.2% [90.4, 95.3], n=400 | 79.5% [75.3, 83.2], n=400 | 83.1% [71.5, 90.5], n=59 |
| BC + PPO sparse | 99.8% ± 0.1 (pooled [99.4, 100.0]; 3 seeds, n=1200) | 95.2% ± 0.4 (pooled [93.8, 96.2]; 3 seeds, n=1200) | 81.2% ± 0.8 (pooled [78.9, 83.3]; 3 seeds, n=1200) | 91.3% [82.3, 96.0], n=69 (s0 only) |
| BC + PPO shaped | 99.8% ± 0.1 (pooled [99.4, 100.0]; 3 seeds, n=1200) | 94.8% ± 1.2 (pooled [93.3, 95.9]; 3 seeds, n=1200) | 81.2% ± 2.2 (pooled [78.9, 83.4]; 3 seeds, n=1200) | not run |

## 2a. Held-out teams, sampled

| Agent | Random | Max base power | Heuristic | PokéChamp |
|---|---|---|---|---|
| PPO from scratch | 94.8% ± 0.5 (pooled [93.4, 95.9]; 3 seeds, n=1200) | 43.3% ± 7.8 (pooled [40.6, 46.2]; 3 seeds, n=1200) | 16.7% ± 6.7 (pooled [14.7, 18.9]; 3 seeds, n=1200) | not run |
| BC only | 99.0% [97.5, 99.6], n=400 | 79.8% [75.5, 83.4], n=400 | 52.2% [47.4, 57.1], n=400 | not run |
| BC + PPO sparse | 99.3% ± 0.4 (pooled [98.7, 99.7]; 3 seeds, n=1200) | 90.5% ± 0.9 (pooled [88.7, 92.0]; 3 seeds, n=1200) | 67.1% ± 1.9 (pooled [64.4, 69.7]; 3 seeds, n=1200) | not run |
| BC + PPO shaped | 99.3% ± 0.4 (pooled [98.7, 99.7]; 3 seeds, n=1200) | 92.1% ± 3.5 (pooled [90.4, 93.5]; 3 seeds, n=1200) | 69.7% ± 1.0 (pooled [67.0, 72.2]; 3 seeds, n=1200) | not run |

## 2b. Train teams, greedy

| Agent | Random | Max base power | Heuristic | PokéChamp |
|---|---|---|---|---|
| PPO from scratch | 95.8% ± 2.5 (pooled [94.5, 96.7]; 3 seeds, n=1344) | 68.8% ± 0.7 (pooled [66.3, 71.2]; 3 seeds, n=1344) | 35.3% ± 4.5 (pooled [32.8, 37.9]; 3 seeds, n=1344) | n/a (held-out teams only) |
| BC only | 99.8% [98.7, 100.0], n=448 | 96.7% [94.5, 98.0], n=448 | 90.6% [87.6, 93.0], n=448 | n/a (held-out teams only) |
| BC + PPO sparse | 100.0% ± 0.0 (pooled [99.7, 100.0]; 3 seeds, n=1344) | 98.4% ± 0.4 (pooled [97.6, 99.0]; 3 seeds, n=1344) | 95.2% ± 0.8 (pooled [93.9, 96.2]; 3 seeds, n=1344) | n/a (held-out teams only) |
| BC + PPO shaped | 99.8% ± 0.0 (pooled [99.3, 99.9]; 3 seeds, n=1344) | 98.7% ± 0.2 (pooled [97.9, 99.2]; 3 seeds, n=1344) | 95.2% ± 0.5 (pooled [93.9, 96.2]; 3 seeds, n=1344) | n/a (held-out teams only) |

## 2c. Train teams, sampled

| Agent | Random | Max base power | Heuristic | PokéChamp |
|---|---|---|---|---|
| PPO from scratch | 95.2% ± 1.9 (pooled [94.0, 96.3]; 3 seeds, n=1344) | 56.8% ± 5.9 (pooled [54.2, 59.5]; 3 seeds, n=1344) | 26.7% ± 4.4 (pooled [24.4, 29.1]; 3 seeds, n=1344) | n/a (held-out teams only) |
| BC only | 99.6% [98.4, 99.9], n=448 | 86.6% [83.1, 89.5], n=448 | 60.3% [55.7, 64.7], n=448 | n/a (held-out teams only) |
| BC + PPO sparse | 99.9% ± 0.1 (pooled [99.5, 100.0]; 3 seeds, n=1344) | 95.3% ± 1.2 (pooled [94.0, 96.3]; 3 seeds, n=1344) | 84.7% ± 3.0 (pooled [82.7, 86.6]; 3 seeds, n=1344) | n/a (held-out teams only) |
| BC + PPO shaped | 99.9% ± 0.1 (pooled [99.5, 100.0]; 3 seeds, n=1344) | 96.2% ± 1.5 (pooled [95.0, 97.1]; 3 seeds, n=1344) | 85.5% ± 2.7 (pooled [83.5, 87.3]; 3 seeds, n=1344) | n/a (held-out teams only) |

### Per run

**heldout, greedy**

| Run | Random | Max base power | Heuristic |
|---|---|---|---|
| bc | 399/400 = 99.8% [98.6, 100.0] | 373/400 = 93.2% [90.4, 95.3] | 318/400 = 79.5% [75.3, 83.2] |
| bcppo-shaped-s0 | 399/400 = 99.8% [98.6, 100.0] | 384/400 = 96.0% [93.6, 97.5] | 315/400 = 78.8% [74.5, 82.5] |
| bcppo-shaped-s1 | 400/400 = 100.0% [99.0, 100.0] | 374/400 = 93.5% [90.6, 95.5] | 328/400 = 82.0% [77.9, 85.5] |
| bcppo-shaped-s2 | 399/400 = 99.8% [98.6, 100.0] | 379/400 = 94.8% [92.1, 96.5] | 332/400 = 83.0% [79.0, 86.4] |
| bcppo-sparse-s0 | 400/400 = 100.0% [99.0, 100.0] | 381/400 = 95.2% [92.7, 96.9] | 326/400 = 81.5% [77.4, 85.0] |
| bcppo-sparse-s1 | 399/400 = 99.8% [98.6, 100.0] | 379/400 = 94.8% [92.1, 96.5] | 321/400 = 80.2% [76.1, 83.9] |
| bcppo-sparse-s2 | 399/400 = 99.8% [98.6, 100.0] | 382/400 = 95.5% [93.0, 97.1] | 327/400 = 81.8% [77.7, 85.2] |
| scratch-sparse-s0 | 371/400 = 92.8% [89.8, 94.9] | 198/400 = 49.5% [44.6, 54.4] | 71/400 = 17.8% [14.3, 21.8] |
| scratch-sparse-s1 | 354/400 = 88.5% [85.0, 91.3] | 188/400 = 47.0% [42.2, 51.9] | 46/400 = 11.5% [8.7, 15.0] |
| scratch-sparse-s2 | 376/400 = 94.0% [91.2, 95.9] | 186/400 = 46.5% [41.7, 51.4] | 97/400 = 24.2% [20.3, 28.7] |

**heldout, sampled**

| Run | Random | Max base power | Heuristic |
|---|---|---|---|
| bc | 396/400 = 99.0% [97.5, 99.6] | 319/400 = 79.8% [75.5, 83.4] | 209/400 = 52.2% [47.4, 57.1] |
| bcppo-shaped-s0 | 396/400 = 99.0% [97.5, 99.6] | 380/400 = 95.0% [92.4, 96.7] | 278/400 = 69.5% [64.8, 73.8] |
| bcppo-shaped-s1 | 397/400 = 99.2% [97.8, 99.7] | 372/400 = 93.0% [90.1, 95.1] | 275/400 = 68.8% [64.0, 73.1] |
| bcppo-shaped-s2 | 399/400 = 99.8% [98.6, 100.0] | 353/400 = 88.2% [84.7, 91.0] | 283/400 = 70.8% [66.1, 75.0] |
| bcppo-sparse-s0 | 397/400 = 99.2% [97.8, 99.7] | 360/400 = 90.0% [86.7, 92.6] | 275/400 = 68.8% [64.0, 73.1] |
| bcppo-sparse-s1 | 396/400 = 99.0% [97.5, 99.6] | 366/400 = 91.5% [88.4, 93.9] | 260/400 = 65.0% [60.2, 69.5] |
| bcppo-sparse-s2 | 399/400 = 99.8% [98.6, 100.0] | 360/400 = 90.0% [86.7, 92.6] | 270/400 = 67.5% [62.8, 71.9] |
| scratch-sparse-s0 | 381/400 = 95.2% [92.7, 96.9] | 205/400 = 51.2% [46.4, 56.1] | 97/400 = 24.2% [20.3, 28.7] |
| scratch-sparse-s1 | 377/400 = 94.2% [91.5, 96.1] | 143/400 = 35.8% [31.2, 40.6] | 47/400 = 11.8% [9.0, 15.3] |
| scratch-sparse-s2 | 380/400 = 95.0% [92.4, 96.7] | 172/400 = 43.0% [38.2, 47.9] | 56/400 = 14.0% [10.9, 17.7] |

**train, greedy**

| Run | Random | Max base power | Heuristic |
|---|---|---|---|
| bc | 447/448 = 99.8% [98.7, 100.0] | 433/448 = 96.7% [94.5, 98.0] | 406/448 = 90.6% [87.6, 93.0] |
| bcppo-shaped-s0 | 447/448 = 99.8% [98.7, 100.0] | 441/448 = 98.4% [96.8, 99.2] | 424/448 = 94.6% [92.2, 96.4] |
| bcppo-shaped-s1 | 447/448 = 99.8% [98.7, 100.0] | 442/448 = 98.7% [97.1, 99.4] | 428/448 = 95.5% [93.2, 97.1] |
| bcppo-shaped-s2 | 447/448 = 99.8% [98.7, 100.0] | 443/448 = 98.9% [97.4, 99.5] | 427/448 = 95.3% [92.9, 96.9] |
| bcppo-sparse-s0 | 448/448 = 100.0% [99.1, 100.0] | 443/448 = 98.9% [97.4, 99.5] | 423/448 = 94.4% [91.9, 96.2] |
| bcppo-sparse-s1 | 448/448 = 100.0% [99.1, 100.0] | 441/448 = 98.4% [96.8, 99.2] | 426/448 = 95.1% [92.7, 96.7] |
| bcppo-sparse-s2 | 448/448 = 100.0% [99.1, 100.0] | 439/448 = 98.0% [96.2, 98.9] | 430/448 = 96.0% [93.7, 97.4] |
| scratch-sparse-s0 | 440/448 = 98.2% [96.5, 99.1] | 306/448 = 68.3% [63.9, 72.4] | 168/448 = 37.5% [33.1, 42.1] |
| scratch-sparse-s1 | 429/448 = 95.8% [93.5, 97.3] | 307/448 = 68.5% [64.1, 72.7] | 135/448 = 30.1% [26.1, 34.5] |
| scratch-sparse-s2 | 418/448 = 93.3% [90.6, 95.3] | 312/448 = 69.6% [65.2, 73.7] | 171/448 = 38.2% [33.8, 42.8] |

**train, sampled**

| Run | Random | Max base power | Heuristic |
|---|---|---|---|
| bc | 446/448 = 99.6% [98.4, 99.9] | 388/448 = 86.6% [83.1, 89.5] | 270/448 = 60.3% [55.7, 64.7] |
| bcppo-shaped-s0 | 447/448 = 99.8% [98.7, 100.0] | 427/448 = 95.3% [92.9, 96.9] | 392/448 = 87.5% [84.1, 90.2] |
| bcppo-shaped-s1 | 448/448 = 100.0% [99.1, 100.0] | 427/448 = 95.3% [92.9, 96.9] | 369/448 = 82.4% [78.6, 85.6] |
| bcppo-shaped-s2 | 447/448 = 99.8% [98.7, 100.0] | 439/448 = 98.0% [96.2, 98.9] | 388/448 = 86.6% [83.1, 89.5] |
| bcppo-sparse-s0 | 448/448 = 100.0% [99.1, 100.0] | 424/448 = 94.6% [92.2, 96.4] | 395/448 = 88.2% [84.8, 90.8] |
| bcppo-sparse-s1 | 447/448 = 99.8% [98.7, 100.0] | 424/448 = 94.6% [92.2, 96.4] | 375/448 = 83.7% [80.0, 86.8] |
| bcppo-sparse-s2 | 447/448 = 99.8% [98.7, 100.0] | 433/448 = 96.7% [94.5, 98.0] | 369/448 = 82.4% [78.6, 85.6] |
| scratch-sparse-s0 | 435/448 = 97.1% [95.1, 98.3] | 285/448 = 63.6% [59.1, 67.9] | 136/448 = 30.4% [26.3, 34.8] |
| scratch-sparse-s1 | 427/448 = 95.3% [92.9, 96.9] | 242/448 = 54.0% [49.4, 58.6] | 98/448 = 21.9% [18.3, 25.9] |
| scratch-sparse-s2 | 418/448 = 93.3% [90.6, 95.3] | 237/448 = 52.9% [48.3, 57.5] | 125/448 = 27.9% [23.9, 32.2] |

## 3. Elo

Maximum-likelihood Bradley-Terry fit of every pairwise count below, anchored at Random = 1000; 95% intervals from 1000 bootstrap resamples of the battles within each pair. Ties count as half a win to each side, and each pair also gets 1 virtual draw so an agent that never won or never lost still gets a finite rating. Our agents are separate greedy and sampled nodes: they are different policies (argmax vs sampling from the same network), so pooling their games would blend two strengths. Bots are one node each. Agent-vs-bot games come from the held-out matrix cells of the same mode, head-to-head games are sampled, and PokéChamp's games attach to the mode they were played in.

| Agent | Elo | 95% CI | Battles |
|---|---|---|---|
| bcppo-sparse-s0[greedy] | 1966 | [1917, 2022] | 1269 |
| bcppo-shaped-s0[greedy] | 1944 | [1894, 1997] | 1200 |
| bc[greedy] | 1925 | [1874, 1977] | 1259 |
| bcppo-sparse-s0[sampled] | 1844 | [1804, 1889] | 1824 |
| bcppo-shaped-s0[sampled] | 1843 | [1803, 1888] | 1824 |
| bc[sampled] | 1725 | [1686, 1767] | 1824 |
| heuristic | 1704 | [1667, 1744] | 3616 |
| pokechamp | 1617 | [1500, 1709] | 128 |
| scratch-sparse-s0[sampled] | 1471 | [1435, 1510] | 1824 |
| maxpower | 1442 | [1405, 1481] | 3616 |
| scratch-sparse-s0[greedy] | 1439 | [1399, 1479] | 1200 |
| random | 1000 | [1000, 1000] | 3616 |

**Pairwise counts**

| A | B | A wins | Ties | B wins | Battles | Source |
|---|---|---|---|---|---|---|
| bc[greedy] | random | 399 | 0 | 1 | 400 | matrix (heldout, greedy) |
| bc[sampled] | random | 396 | 0 | 4 | 400 | matrix (heldout, sampled) |
| bc[greedy] | maxpower | 373 | 0 | 27 | 400 | matrix (heldout, greedy) |
| bc[sampled] | maxpower | 319 | 0 | 81 | 400 | matrix (heldout, sampled) |
| bc[greedy] | heuristic | 318 | 0 | 82 | 400 | matrix (heldout, greedy) |
| bc[sampled] | heuristic | 209 | 0 | 191 | 400 | matrix (heldout, sampled) |
| bcppo-shaped-s0[greedy] | random | 399 | 0 | 1 | 400 | matrix (heldout, greedy) |
| bcppo-shaped-s0[sampled] | random | 396 | 0 | 4 | 400 | matrix (heldout, sampled) |
| bcppo-shaped-s0[greedy] | maxpower | 384 | 0 | 16 | 400 | matrix (heldout, greedy) |
| bcppo-shaped-s0[sampled] | maxpower | 380 | 0 | 20 | 400 | matrix (heldout, sampled) |
| bcppo-shaped-s0[greedy] | heuristic | 315 | 0 | 85 | 400 | matrix (heldout, greedy) |
| bcppo-shaped-s0[sampled] | heuristic | 278 | 0 | 122 | 400 | matrix (heldout, sampled) |
| bcppo-sparse-s0[greedy] | random | 400 | 0 | 0 | 400 | matrix (heldout, greedy) |
| bcppo-sparse-s0[sampled] | random | 397 | 0 | 3 | 400 | matrix (heldout, sampled) |
| bcppo-sparse-s0[greedy] | maxpower | 381 | 0 | 19 | 400 | matrix (heldout, greedy) |
| bcppo-sparse-s0[sampled] | maxpower | 360 | 0 | 40 | 400 | matrix (heldout, sampled) |
| bcppo-sparse-s0[greedy] | heuristic | 326 | 0 | 74 | 400 | matrix (heldout, greedy) |
| bcppo-sparse-s0[sampled] | heuristic | 275 | 0 | 125 | 400 | matrix (heldout, sampled) |
| scratch-sparse-s0[greedy] | random | 371 | 0 | 29 | 400 | matrix (heldout, greedy) |
| scratch-sparse-s0[sampled] | random | 381 | 0 | 19 | 400 | matrix (heldout, sampled) |
| scratch-sparse-s0[greedy] | maxpower | 198 | 0 | 202 | 400 | matrix (heldout, greedy) |
| scratch-sparse-s0[sampled] | maxpower | 205 | 0 | 195 | 400 | matrix (heldout, sampled) |
| scratch-sparse-s0[greedy] | heuristic | 71 | 0 | 329 | 400 | matrix (heldout, greedy) |
| scratch-sparse-s0[sampled] | heuristic | 97 | 0 | 303 | 400 | matrix (heldout, sampled) |
| random | maxpower | 25 | 0 | 183 | 208 | round robin (sampled) |
| random | heuristic | 0 | 0 | 208 | 208 | round robin (sampled) |
| maxpower | heuristic | 31 | 0 | 177 | 208 | round robin (sampled) |
| bc[sampled] | bcppo-shaped-s0[sampled] | 76 | 0 | 132 | 208 | round robin (sampled) |
| bc[sampled] | bcppo-sparse-s0[sampled] | 72 | 0 | 136 | 208 | round robin (sampled) |
| bc[sampled] | scratch-sparse-s0[sampled] | 178 | 0 | 30 | 208 | round robin (sampled) |
| bcppo-shaped-s0[sampled] | bcppo-sparse-s0[sampled] | 97 | 0 | 111 | 208 | round robin (sampled) |
| bcppo-shaped-s0[sampled] | scratch-sparse-s0[sampled] | 183 | 0 | 25 | 208 | round robin (sampled) |
| bcppo-sparse-s0[sampled] | scratch-sparse-s0[sampled] | 189 | 0 | 19 | 208 | round robin (sampled) |
| bc[greedy] | pokechamp | 49 | 0 | 10 | 59 | PokéChamp JSONL (greedy) |
| bcppo-sparse-s0[greedy] | pokechamp | 63 | 0 | 6 | 69 | PokéChamp JSONL (greedy) |

## 4. Cost

**PokéChamp vs ours, from the PokéChamp JSONL** (mean ms per decision per battle, timeouts and errors included; the ratio only where the battles ran on this laptop's GPU, NVIDIA GeForce RTX 5060 Laptop GPU)

| Agent | Ours (ms) | PokéChamp (ms) | PokéChamp / ours | PokéChamp model | Machine GPU | Battles |
|---|---|---|---|---|---|---|
| bc | 2.19 | 45,738 | 20,845x | llama3.1:8b | NVIDIA GeForce RTX 5060 Laptop GPU | 59 |
| bcppo-sparse-s0 | 1.82 | 28,215 | different machine, ratio not comparable | llama3.1:8b | NVIDIA GeForce RTX 5070 | 69 |

PokéChamp's battles ran on 2 machines (Machine GPU, the `gpu` field of each JSONL line: bc on NVIDIA GeForce RTX 5060 Laptop GPU; bcppo-sparse-s0 on NVIDIA GeForce RTX 5070). Every line has the same PokéChamp settings (model, algorithm, commit f5c359e), so the win rates from every machine count. Latency only compares on one machine: the ratio uses only battles on this laptop's GPU.

**Our ms per decision** (BC vs Random, held-out teams, greedy, one battle at a time; warm: the first decision, which pays for warm-up, left out; includes encoding the battle and the legal-action mask)

| Device | ms / decision | Decisions | Battles | Hardware |
|---|---|---|---|---|
| CPU | 1.64 | 2023 | 64 | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, 2 torch threads |
| CUDA | 2.72 | 2114 | 64 | NVIDIA GeForce RTX 5060 Laptop GPU |

**Parameters:** 2,831,508 (every agent has the same network)

**Training wall-clock** (from each run's log.csv and config.json)

| Run | Hours | Device | CPU | Logical cores | GPU | Battles | Read from |
|---|---|---|---|---|---|---|---|
| bcppo-shaped-s0 | 0.72 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-shaped-s0 |
| bcppo-shaped-s1 | 0.80 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-shaped-s1 |
| bcppo-shaped-s2 | 0.79 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-shaped-s2 |
| bcppo-sparse-s0 | 0.74 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-sparse-s0 |
| bcppo-sparse-s1 | 0.80 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-sparse-s1 |
| bcppo-sparse-s2 | 0.81 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/bcppo-sparse-s2 |
| scratch-sparse-s0 | 0.71 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/scratch-sparse-s0 |
| scratch-sparse-s1 | 0.85 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/scratch-sparse-s1 |
| scratch-sparse-s2 | 0.85 | cpu | Intel64 Family 6 Model 186 Stepping 2, GenuineIntel | 16 | NVIDIA GeForce RTX 5060 Laptop GPU | 15,000 | results/runs/scratch-sparse-s2 |

## 5. BC sanity check

Held-out human decisions (`models/bc/bc-best/eval_test.json`, split `test`, 1,248,221 decisions):

| Predictor | Top-1 | Top-3 |
|---|---|---|
| random (baseline) | 18.5% | 49.8% |
| common (baseline) | 35.2% | 76.8% |
| max_bp (baseline) | 35.3% | 76.2% |
| v3-seed0 (BC model) | 62.6% | 92.2% |

## 6. Battles and gaps

| Source | Battles |
|---|---|
| Matrix cells | 50,880 |
| Elo round robin (bot vs bot, head to head) | 1,872 |
| Cost | 128 |
| PokéChamp (wins + losses + ties) | 128 |

- No PokéChamp games: bcppo-shaped-s0, bcppo-shaped-s1, bcppo-shaped-s2, bcppo-sparse-s1, bcppo-sparse-s2, scratch-sparse-s0, scratch-sparse-s1, scratch-sparse-s2

## 7. Generalization

From the saved matrix cells only (no battles of its own). Recipes pool all their seeds' battles; intervals are 95% Wilson on the pooled battles. The intervals treat every battle as independent, so they capture battle-to-battle noise but not team-level variance.

### 7a. Train vs held-out teams

Gap = train win rate minus held-out win rate, in percentage points.

| Agent | Opponent | Mode | Train teams | Held-out teams | Gap (points) | CIs overlap |
|---|---|---|---|---|---|---|
| PPO from scratch | Random | greedy | 95.8% [94.5, 96.7], n=1344 | 91.8% [90.1, 93.2], n=1200 | +4.0 | no |
| PPO from scratch | Random | sampled | 95.2% [94.0, 96.3], n=1344 | 94.8% [93.4, 95.9], n=1200 | +0.4 | yes |
| PPO from scratch | Max base power | greedy | 68.8% [66.3, 71.2], n=1344 | 47.7% [44.9, 50.5], n=1200 | +21.2 | no |
| PPO from scratch | Max base power | sampled | 56.8% [54.2, 59.5], n=1344 | 43.3% [40.6, 46.2], n=1200 | +13.5 | no |
| PPO from scratch | Heuristic | greedy | 35.3% [32.8, 37.9], n=1344 | 17.8% [15.8, 20.1], n=1200 | +17.4 | no |
| PPO from scratch | Heuristic | sampled | 26.7% [24.4, 29.1], n=1344 | 16.7% [14.7, 18.9], n=1200 | +10.0 | no |
| BC only | Random | greedy | 99.8% [98.7, 100.0], n=448 | 99.8% [98.6, 100.0], n=400 | +0.0 | yes |
| BC only | Random | sampled | 99.6% [98.4, 99.9], n=448 | 99.0% [97.5, 99.6], n=400 | +0.6 | yes |
| BC only | Max base power | greedy | 96.7% [94.5, 98.0], n=448 | 93.2% [90.4, 95.3], n=400 | +3.4 | yes |
| BC only | Max base power | sampled | 86.6% [83.1, 89.5], n=448 | 79.8% [75.5, 83.4], n=400 | +6.9 | yes |
| BC only | Heuristic | greedy | 90.6% [87.6, 93.0], n=448 | 79.5% [75.3, 83.2], n=400 | +11.1 | no |
| BC only | Heuristic | sampled | 60.3% [55.7, 64.7], n=448 | 52.2% [47.4, 57.1], n=400 | +8.0 | yes |
| BC + PPO sparse | Random | greedy | 100.0% [99.7, 100.0], n=1344 | 99.8% [99.4, 100.0], n=1200 | +0.2 | yes |
| BC + PPO sparse | Random | sampled | 99.9% [99.5, 100.0], n=1344 | 99.3% [98.7, 99.7], n=1200 | +0.5 | yes |
| BC + PPO sparse | Max base power | greedy | 98.4% [97.6, 99.0], n=1344 | 95.2% [93.8, 96.2], n=1200 | +3.3 | no |
| BC + PPO sparse | Max base power | sampled | 95.3% [94.0, 96.3], n=1344 | 90.5% [88.7, 92.0], n=1200 | +4.8 | no |
| BC + PPO sparse | Heuristic | greedy | 95.2% [93.9, 96.2], n=1344 | 81.2% [78.9, 83.3], n=1200 | +14.0 | no |
| BC + PPO sparse | Heuristic | sampled | 84.7% [82.7, 86.6], n=1344 | 67.1% [64.4, 69.7], n=1200 | +17.7 | no |
| BC + PPO shaped | Random | greedy | 99.8% [99.3, 99.9], n=1344 | 99.8% [99.4, 100.0], n=1200 | -0.1 | yes |
| BC + PPO shaped | Random | sampled | 99.9% [99.5, 100.0], n=1344 | 99.3% [98.7, 99.7], n=1200 | +0.5 | yes |
| BC + PPO shaped | Max base power | greedy | 98.7% [97.9, 99.2], n=1344 | 94.8% [93.3, 95.9], n=1200 | +3.9 | no |
| BC + PPO shaped | Max base power | sampled | 96.2% [95.0, 97.1], n=1344 | 92.1% [90.4, 93.5], n=1200 | +4.1 | no |
| BC + PPO shaped | Heuristic | greedy | 95.2% [93.9, 96.2], n=1344 | 81.2% [78.9, 83.4], n=1200 | +13.9 | no |
| BC + PPO shaped | Heuristic | sampled | 85.5% [83.5, 87.3], n=1344 | 69.7% [67.0, 72.2], n=1200 | +15.8 | no |

### 7b. Held-out teams, by our team

Win rate with each held-out team as ours, against all 4 held-out teams (100 battles per run and team, up to 300 for a recipe).

| Agent | Opponent | Mode | sun | hazard_stack | bulky_setup | sticky_webs |
|---|---|---|---|---|---|---|
| PPO from scratch | Random | greedy | 92.0% | 91.7% | 94.7% | 88.7% |
| PPO from scratch | Random | sampled | 93.3% | 96.0% | 96.3% | 93.7% |
| PPO from scratch | Max base power | greedy | 48.3% | 41.3% | 64.7% | 36.3% |
| PPO from scratch | Max base power | sampled | 41.0% | 36.3% | 60.7% | 35.3% |
| PPO from scratch | Heuristic | greedy | 13.0% | 10.7% | 33.7% | 14.0% |
| PPO from scratch | Heuristic | sampled | 16.0% | 11.0% | 27.0% | 12.7% |
| BC only | Random | greedy | 99.0% | 100.0% | 100.0% | 100.0% |
| BC only | Random | sampled | 98.0% | 100.0% | 99.0% | 99.0% |
| BC only | Max base power | greedy | 87.0% | 90.0% | 100.0% | 96.0% |
| BC only | Max base power | sampled | 75.0% | 74.0% | 91.0% | 79.0% |
| BC only | Heuristic | greedy | 82.0% | 69.0% | 94.0% | 73.0% |
| BC only | Heuristic | sampled | 45.0% | 55.0% | 71.0% | 38.0% |
| BC + PPO sparse | Random | greedy | 100.0% | 100.0% | 100.0% | 99.3% |
| BC + PPO sparse | Random | sampled | 98.7% | 99.3% | 100.0% | 99.3% |
| BC + PPO sparse | Max base power | greedy | 93.0% | 93.3% | 99.3% | 95.0% |
| BC + PPO sparse | Max base power | sampled | 87.0% | 84.7% | 98.0% | 92.3% |
| BC + PPO sparse | Heuristic | greedy | 79.7% | 68.3% | 96.7% | 80.0% |
| BC + PPO sparse | Heuristic | sampled | 64.3% | 53.0% | 89.7% | 61.3% |
| BC + PPO shaped | Random | greedy | 99.3% | 100.0% | 100.0% | 100.0% |
| BC + PPO shaped | Random | sampled | 97.7% | 99.7% | 100.0% | 100.0% |
| BC + PPO shaped | Max base power | greedy | 90.7% | 91.7% | 99.7% | 97.0% |
| BC + PPO shaped | Max base power | sampled | 89.0% | 92.7% | 98.7% | 88.0% |
| BC + PPO shaped | Heuristic | greedy | 84.0% | 69.7% | 96.0% | 75.3% |
| BC + PPO shaped | Heuristic | sampled | 68.3% | 57.3% | 92.0% | 61.0% |

### 7c. Held-out teams, by opponent team

Win rate against each held-out team, with all 4 held-out teams as ours (same battle counts as 7b).

| Agent | Opponent | Mode | sun | hazard_stack | bulky_setup | sticky_webs |
|---|---|---|---|---|---|---|
| PPO from scratch | Random | greedy | 87.7% | 93.7% | 87.3% | 98.3% |
| PPO from scratch | Random | sampled | 90.0% | 97.0% | 94.7% | 97.7% |
| PPO from scratch | Max base power | greedy | 43.7% | 58.0% | 30.3% | 58.7% |
| PPO from scratch | Max base power | sampled | 38.3% | 52.3% | 31.0% | 51.7% |
| PPO from scratch | Heuristic | greedy | 14.7% | 30.0% | 7.7% | 19.0% |
| PPO from scratch | Heuristic | sampled | 15.0% | 27.3% | 9.3% | 15.0% |
| BC only | Random | greedy | 100.0% | 100.0% | 99.0% | 100.0% |
| BC only | Random | sampled | 100.0% | 99.0% | 99.0% | 98.0% |
| BC only | Max base power | greedy | 96.0% | 99.0% | 92.0% | 86.0% |
| BC only | Max base power | sampled | 78.0% | 89.0% | 75.0% | 77.0% |
| BC only | Heuristic | greedy | 81.0% | 88.0% | 77.0% | 72.0% |
| BC only | Heuristic | sampled | 61.0% | 50.0% | 47.0% | 51.0% |
| BC + PPO sparse | Random | greedy | 100.0% | 100.0% | 99.3% | 100.0% |
| BC + PPO sparse | Random | sampled | 99.0% | 99.7% | 98.7% | 100.0% |
| BC + PPO sparse | Max base power | greedy | 90.7% | 98.7% | 98.7% | 92.7% |
| BC + PPO sparse | Max base power | sampled | 88.7% | 96.3% | 86.7% | 90.3% |
| BC + PPO sparse | Heuristic | greedy | 82.0% | 89.0% | 77.7% | 76.0% |
| BC + PPO sparse | Heuristic | sampled | 70.3% | 73.3% | 62.3% | 62.3% |
| BC + PPO shaped | Random | greedy | 100.0% | 100.0% | 99.7% | 99.7% |
| BC + PPO shaped | Random | sampled | 99.7% | 99.0% | 99.7% | 99.0% |
| BC + PPO shaped | Max base power | greedy | 93.0% | 98.7% | 97.0% | 90.3% |
| BC + PPO shaped | Max base power | sampled | 89.0% | 95.0% | 94.3% | 90.0% |
| BC + PPO shaped | Heuristic | greedy | 84.0% | 84.7% | 78.7% | 77.7% |
| BC + PPO shaped | Heuristic | sampled | 74.3% | 74.3% | 67.3% | 62.7% |

### 7d. Leave one team out

Every comparison between two recipes on held-out teams, redone with one team left out of both recipes' battles: once as our team ("our <team>") and once as the opponent's ("their <team>"), 8 leave-outs in all. The A and B columns give the lowest and highest of each recipe's leave-one-out win rates; "Direction" says whether A - B keeps its sign in every leave-out (a difference of zero counts as a change).

| A vs B | Opponent | Mode | A - B (points) | A, one team left out | B, one team left out | A - B, one team left out | Direction |
|---|---|---|---|---|---|---|---|
| BC only vs PPO from scratch | Random | greedy | +8.0 | 99.7% - 100.0% | 89.6% - 93.2% | +6.6 to +10.1 | kept |
| BC only vs PPO from scratch | Random | sampled | +4.2 | 98.7% - 99.3% | 93.9% - 96.4% | +2.2 to +5.4 | kept |
| BC only vs PPO from scratch | Max base power | greedy | +45.6 | 91.0% - 95.7% | 42.0% - 53.4% | +40.2 to +51.7 | kept |
| BC only vs PPO from scratch | Max base power | sampled | +36.4 | 76.0% - 81.7% | 37.6% - 47.4% | +33.9 to +40.1 | kept |
| BC only vs PPO from scratch | Heuristic | greedy | +61.7 | 74.7% - 83.0% | 12.6% - 21.2% | +59.1 to +64.6 | kept |
| BC only vs PPO from scratch | Heuristic | sampled | +35.6 | 46.0% - 57.0% | 13.1% - 19.1% | +32.1 to +39.9 | kept |
| BC + PPO sparse vs PPO from scratch | Random | greedy | +8.1 | 99.8% - 100.0% | 89.6% - 93.2% | +6.7 to +10.2 | kept |
| BC + PPO sparse vs PPO from scratch | Random | sampled | +4.5 | 99.1% - 99.6% | 93.9% - 96.4% | +3.0 to +5.2 | kept |
| BC + PPO sparse vs PPO from scratch | Max base power | greedy | +47.5 | 93.8% - 96.7% | 42.0% - 53.4% | +40.6 to +52.0 | kept |
| BC + PPO sparse vs PPO from scratch | Max base power | sampled | +47.2 | 88.0% - 92.4% | 37.6% - 47.4% | +43.9 to +50.4 | kept |
| BC + PPO sparse vs PPO from scratch | Heuristic | greedy | +63.3 | 76.0% - 85.4% | 12.6% - 21.2% | +61.1 to +65.4 | kept |
| BC + PPO sparse vs PPO from scratch | Heuristic | sampled | +50.4 | 59.6% - 71.8% | 13.1% - 19.1% | +46.3 to +53.2 | kept |
| BC + PPO shaped vs PPO from scratch | Random | greedy | +8.1 | 99.8% - 100.0% | 89.6% - 93.2% | +6.7 to +10.3 | kept |
| BC + PPO shaped vs PPO from scratch | Random | sampled | +4.5 | 99.1% - 99.9% | 93.9% - 96.4% | +2.8 to +5.6 | kept |
| BC + PPO shaped vs PPO from scratch | Max base power | greedy | +47.1 | 93.1% - 96.2% | 42.0% - 53.4% | +40.6 to +52.2 | kept |
| BC + PPO shaped vs PPO from scratch | Max base power | sampled | +48.7 | 89.9% - 93.4% | 37.6% - 47.4% | +43.9 to +52.3 | kept |
| BC + PPO shaped vs PPO from scratch | Heuristic | greedy | +63.4 | 76.3% - 85.1% | 12.6% - 21.2% | +60.9 to +66.3 | kept |
| BC + PPO shaped vs PPO from scratch | Heuristic | sampled | +53.0 | 62.2% - 73.8% | 13.1% - 19.1% | +49.0 to +55.2 | kept |
| BC + PPO sparse vs BC only | Random | greedy | +0.1 | 99.8% - 100.0% | 99.7% - 100.0% | -0.2 to +0.3 | changes when leaving out our sun, their bulky_setup |
| BC + PPO sparse vs BC only | Random | sampled | +0.3 | 99.1% - 99.6% | 98.7% - 99.3% | -0.2 to +0.8 | changes when leaving out their sticky_webs |
| BC + PPO sparse vs BC only | Max base power | greedy | +1.9 | 93.8% - 96.7% | 91.0% - 95.7% | +0.3 to +4.3 | kept |
| BC + PPO sparse vs BC only | Max base power | sampled | +10.8 | 88.0% - 92.4% | 76.0% - 81.7% | +9.9 to +12.0 | kept |
| BC + PPO sparse vs BC only | Heuristic | greedy | +1.7 | 76.0% - 85.4% | 74.7% - 83.0% | -0.1 to +3.0 | changes when leaving out our sticky_webs |
| BC + PPO sparse vs BC only | Heuristic | sampled | +14.8 | 59.6% - 71.8% | 46.0% - 57.0% | +12.0 to +20.4 | kept |
| BC + PPO shaped vs BC only | Random | greedy | +0.1 | 99.8% - 100.0% | 99.7% - 100.0% | -0.1 to +0.2 | changes when leaving out our sun, their bulky_setup |
| BC + PPO shaped vs BC only | Random | sampled | +0.3 | 99.1% - 99.9% | 98.7% - 99.3% | +0.1 to +0.6 | kept |
| BC + PPO shaped vs BC only | Max base power | greedy | +1.5 | 93.1% - 96.2% | 91.0% - 95.7% | +0.3 to +3.0 | kept |
| BC + PPO shaped vs BC only | Max base power | sampled | +12.3 | 89.9% - 93.4% | 76.0% - 81.7% | +10.0 to +14.4 | kept |
| BC + PPO shaped vs BC only | Heuristic | greedy | +1.7 | 76.3% - 85.1% | 74.7% - 83.0% | +0.4 to +3.4 | kept |
| BC + PPO shaped vs BC only | Heuristic | sampled | +17.4 | 62.2% - 73.8% | 46.0% - 57.0% | +15.1 to +22.4 | kept |
| BC + PPO shaped vs BC + PPO sparse | Random | greedy | +0.0 | 99.8% - 100.0% | 99.8% - 100.0% | -0.2 to +0.2 | no direction (tied) |
| BC + PPO shaped vs BC + PPO sparse | Random | sampled | +0.0 | 99.1% - 99.9% | 99.1% - 99.6% | -0.3 to +0.3 | no direction (tied) |
| BC + PPO shaped vs BC + PPO sparse | Max base power | greedy | -0.4 | 93.1% - 96.2% | 93.8% - 96.7% | -1.3 to +0.2 | changes when leaving out our sun, our hazard_stack, their bulky_setup, their sticky_webs |
| BC + PPO shaped vs BC + PPO sparse | Max base power | sampled | +1.6 | 89.9% - 93.4% | 88.0% - 92.4% | -0.6 to +3.6 | changes when leaving out our hazard_stack, their bulky_setup |
| BC + PPO shaped vs BC + PPO sparse | Heuristic | greedy | +0.1 | 76.3% - 85.1% | 76.0% - 85.4% | -1.3 to +1.7 | changes when leaving out our sun, our hazard_stack, their sun, their bulky_setup, their sticky_webs |
| BC + PPO shaped vs BC + PPO sparse | Heuristic | sampled | +2.6 | 62.2% - 73.8% | 59.6% - 71.8% | +1.8 to +3.6 | kept |
