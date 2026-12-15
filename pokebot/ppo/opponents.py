"""
The opponent pool for PPO rollouts and the random-team Teambuilder.

--opponents is a comma-separated list of name:weight, e.g. the default
"heuristic:0.4,maxpower:0.2,random:0.1,bc:0.3". Every iteration splits its
battles across the opponents by weight. "bc" is a frozen PokeBotPlayer on
models/bc/bc-best/best.pt that samples its moves.
"""

import random
from pathlib import Path
from typing import Any

from poke_env import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer
from poke_env.player import Player
from poke_env.teambuilder import Teambuilder

from pokebot.model import PolicyValueNet
from pokebot.player import PokeBotPlayer
from pokebot.teams import load_team, team_set

#Constants
BOTS = {
    "random": RandomPlayer,
    "maxpower": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer,
}
OPPONENT_NAMES = (*BOTS, "bc")
DEFAULT_OPPONENTS = "heuristic:0.4,maxpower:0.2,random:0.1,bc:0.3"


#Opponent Pool
def parse_opponents(spec: str) -> list[tuple[str, float]]:
    """
    Parse "name:weight,..." into (name, weight) pairs with weights summing to 1.

    Raises
    ------
    ValueError
        On an unknown name, a repeated name, or a weight that isn't > 0.
    """
    pairs = []
    for part in spec.split(","):
        name, _, weight = part.strip().partition(":")
        if name not in OPPONENT_NAMES:
            raise ValueError(f"unknown opponent {name!r}; choose from {', '.join(OPPONENT_NAMES)}")
        try:
            w = float(weight)
        except ValueError:
            raise ValueError(f"opponent {name!r} needs a weight, e.g. {name}:0.5") from None
        if not w > 0:
            raise ValueError(f"opponent {name!r} has weight {weight}; weights must be > 0")
        pairs.append((name, w))
    names = [n for n, _ in pairs]
    if len(set(names)) != len(names):
        raise ValueError(f"an opponent is listed twice in {spec!r}")
    total = sum(w for _, w in pairs)
    return [(n, w / total) for n, w in pairs]


def split_battles(n: int, weights: list[float]) -> list[int]:
    """Split *n* battles by *weights* (largest remainder), so the parts sum to exactly *n*."""
    raw = [n * w for w in weights]
    counts = [int(r) for r in raw]
    by_remainder = sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in by_remainder[: n - sum(counts)]:
        counts[i] += 1
    return counts


def make_opponent(name: str, bc_net: PolicyValueNet | None, **player_kwargs: Any) -> Player:
    """
    A Player for opponent *name*. *bc_net* (on the CPU) is required for "bc".

    *player_kwargs* go to the Player (account, format, server, team, ...).
    """
    if name in BOTS:
        return BOTS[name](**player_kwargs)
    if bc_net is None:
        raise ValueError("the bc opponent needs the BC network")
    return PokeBotPlayer(net=bc_net, greedy=False, **player_kwargs)


#Teams
class RandomTeamBuilder(Teambuilder):
    """Hands out a random team from a list of team files for every battle, with its own seeded RNG."""

    def __init__(self, paths: list[Path], seed: int):
        self.names = [p.name for p in paths]
        self.packed = [self.join_team(self.parse_showdown_team(load_team(p))) for p in paths]
        self.rng = random.Random(seed)

    @classmethod
    def from_set(cls, name: str, seed: int) -> "RandomTeamBuilder":
        """A builder over teams.team_set(*name*)."""
        return cls(team_set(name), seed)

    def yield_team(self) -> str:
        """A random team from the list, packed for Showdown (poke-env calls this for every battle)."""
        return self.rng.choice(self.packed)
