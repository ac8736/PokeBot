"""
Elo ratings from pairwise battle counts, fitted by maximum likelihood
(Bradley-Terry), with bootstrap confidence intervals.

A pair is (a, b, wins of a, ties, wins of b). Under Bradley-Terry, a beats b
with probability g_a / (g_a + g_b); ratings are Elo = 400 log10(g / g_anchor) +
anchor_elo, so a 400-point gap means 10:1 odds.

Ties count as half a win to each side. Every pair that was played also gets one
virtual draw, so an agent that never won (or never lost) still has a finite
maximum-likelihood rating; with 200+ battles per pair it moves ratings by a few
points at most.
"""

import numpy as np

#Constants
VIRTUAL_DRAWS = 1.0  #per played pair, see the module docstring
MAX_ITERS = 100_000
TOLERANCE = 1e-10


#Helpers
def _components(agents: list[str], pairs: list[tuple]) -> dict[str, int]:
    """Connected component number of every agent, over pairs with at least one battle."""
    parent = {a: a for a in agents}
    def find(a: str) -> str:
        """Root of *a*'s component (union-find with path halving)."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, wins, ties, losses in pairs:
        if wins + ties + losses > 0:
            parent[find(a)] = find(b)
    roots = {find(a) for a in agents}
    number = {r: i for i, r in enumerate(sorted(roots))}
    return {a: number[find(a)] for a in agents}


def _fit_strengths(agents: list[str], pairs: list[tuple]) -> np.ndarray:
    """Bradley-Terry strengths by Hunter's MM iteration (agents must be connected)."""
    index = {a: i for i, a in enumerate(agents)}
    k = len(agents)
    score = np.zeros(k)         #wins + half the ties + half the virtual draws
    games = np.zeros((k, k))    #battles between i and j, virtual draws included
    for a, b, wins, ties, losses in pairs:
        n = wins + ties + losses
        if n == 0:
            continue
        i, j = index[a], index[b]
        score[i] += wins + 0.5 * ties + 0.5 * VIRTUAL_DRAWS
        score[j] += losses + 0.5 * ties + 0.5 * VIRTUAL_DRAWS
        games[i, j] += n + VIRTUAL_DRAWS
        games[j, i] += n + VIRTUAL_DRAWS
    g = np.ones(k)
    for _ in range(MAX_ITERS):
        denom = (games / (g[:, None] + g[None, :])).sum(axis=1)
        new = score / denom
        new /= np.exp(np.log(new).mean())  #fix the scale; only ratios matter
        if np.max(np.abs(np.log(new) - np.log(g))) < TOLERANCE:
            return new
        g = new
    return g


#Fitting
def fit_bradley_terry(pairs: list[tuple], anchor: str = "random", anchor_elo: float = 1000.0) -> dict:
    """
    Maximum-likelihood Elo ratings from pairwise counts.

    Parameters
    ----------
    pairs : list of tuple
        (a, b, wins of a, ties, wins of b) per pair of agents.
    anchor : str
        Agent pinned at *anchor_elo* (default: "random").
    anchor_elo : float
        The anchor's rating (default: 1000).

    Returns
    -------
    dict
        "ratings" (agent -> Elo, only agents connected to the anchor),
        "dropped" (agents with no path of battles to the anchor), and
        "games" (agent -> real battles played, virtual draws excluded).
    """
    agents = sorted({a for p in pairs for a in p[:2]})
    if anchor not in agents:
        raise ValueError(f"anchor {anchor!r} played no battles")
    component = _components(agents, pairs)
    kept = [a for a in agents if component[a] == component[anchor]]
    kept_pairs = [p for p in pairs if p[0] in kept and p[1] in kept]
    g = _fit_strengths(kept, kept_pairs)
    base = g[kept.index(anchor)]
    ratings = {a: anchor_elo + 400 * np.log10(g[i] / base) for i, a in enumerate(kept)}
    games = {a: 0 for a in agents}
    for a, b, wins, ties, losses in pairs:
        games[a] += wins + ties + losses
        games[b] += wins + ties + losses
    return {"ratings": {a: float(r) for a, r in ratings.items()},
            "dropped": [a for a in agents if a not in kept], "games": games}


def bootstrap(pairs: list[tuple], reps: int, seed: int = 0, anchor: str = "random",
              anchor_elo: float = 1000.0) -> dict[str, list[float]]:
    """
    95% percentile intervals of the Elo ratings, resampling battles within each pair.

    Each replicate draws every pair's (wins, ties, losses) from a multinomial
    with that pair's battle count and observed proportions, then refits.

    Parameters
    ----------
    pairs : list of tuple
        As for fit_bradley_terry.
    reps : int
        Number of bootstrap replicates.
    seed : int
        Seed of the resampling, so reports are reproducible (default: 0).
    anchor, anchor_elo
        As for fit_bradley_terry.

    Returns
    -------
    dict[str, list[float]]
        Agent -> [2.5th, 97.5th percentile] (the anchor's is [anchor_elo, anchor_elo]).
    """
    rng = np.random.default_rng(seed)
    kept = fit_bradley_terry(pairs, anchor, anchor_elo)["ratings"]
    samples = {a: [] for a in kept}
    for _ in range(reps):
        resampled = []
        for a, b, wins, ties, losses in pairs:
            n = wins + ties + losses
            if n == 0:
                continue
            w, t, l = rng.multinomial(n, np.array([wins, ties, losses]) / n)
            resampled.append((a, b, int(w), int(t), int(l)))
        ratings = fit_bradley_terry(resampled, anchor, anchor_elo)["ratings"]
        for a in kept:
            samples[a].append(ratings[a])
    return {a: [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))] for a, s in samples.items()}
