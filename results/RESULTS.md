# PokeBot results

Generated 2026-12-14T13:08:28 by `scripts/eval_matrix.py` from `results/2026-12-13` (evaluation started 2026-12-13T16:35:15 at commit `4389107`; report at commit `4b8ebd4`).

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
