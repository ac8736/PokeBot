"""
Reward functions for PPO, chosen by name with ppo_train.py --reward.

A reward function sees every recorded decision (on_step, which may store one
number per step, e.g. a potential Phi(s) for shaping) and turns a finished
battle into one reward per step (rewards).

- "sparse": +1 for a win, -1 for a loss, 0 for a tie, all on the battle's last step.
- "shaped": sparse plus potential-based shaping (Ng, Harada & Russell, 1999),
      r'_t = r_t + gamma * Phi(s_{t+1}) - Phi(s_t),   Phi(terminal) = 0,
  which leaves the optimal policy unchanged. s_t is our t-th recorded decision
  in the battle; the opponent's moves until our next decision belong to the
  transition. Phi compares the two sides' remaining HP and Pokémon:
      Phi(s) = hp_coef * (mean HP fraction of our 6 - mean of theirs)
             + alive_coef * (our alive - their alive) / 6
  with fainted Pokémon at 0 HP and opponents we haven't seen (or whose HP is
  unknown) at full HP. |Phi| <= hp_coef + alive_coef <= MAX_ABS_PHI = 0.5.

Shaped rewards go into the buffer like sparse ones, so GAE's returns, and with
them the critic's targets, are SHAPED returns. Because the shaping telescopes,
the discounted shaped return from step t is exactly G_t - Phi(s_t) (G_t the
sparse return), so it lies in [-1.5, 1.5]: every run divides value targets by
--value-scale (default 1.5), which fits that range into the tanh value head
without changing sparse runs.
"""

import numpy as np
from poke_env.battle import AbstractBattle, Pokemon

#Constants
TEAM_SIZE = 6
MAX_ABS_PHI = 0.5  #shaped returns stay within 1 + MAX_ABS_PHI = --value-scale's default 1.5
DEFAULT_HP_COEF = 0.25
DEFAULT_ALIVE_COEF = 0.25


#Rewards
class RewardFn:
    """Base class: no per-step value, the outcome on the last step."""

    name = "base"

    def on_step(self, battle: AbstractBattle) -> float:
        """A number stored with each recorded decision (default 0.0)."""
        return 0.0

    def rewards(self, aux: np.ndarray, outcome: float, gamma: float) -> np.ndarray:
        """
        One reward per step of a finished battle.

        Parameters
        ----------
        aux : np.ndarray
            The on_step values of the battle's steps, in order.
        outcome : float
            +1 win, -1 loss, 0 tie.
        gamma : float
            Discount factor (for potential-based shaping).

        Returns
        -------
        np.ndarray
            float32 rewards, same length as *aux*.
        """
        raise NotImplementedError


class SparseReward(RewardFn):
    """+1 / -1 / 0 on the last step, 0 everywhere else."""

    name = "sparse"

    def rewards(self, aux: np.ndarray, outcome: float, gamma: float) -> np.ndarray:
        """One reward per step: 0 everywhere except *outcome* on the last step."""
        out = np.zeros(len(aux), dtype=np.float32)
        out[-1] = outcome
        return out


def hp_fraction(mon: Pokemon) -> float:
    """0 if fainted, 1 if its HP is unknown (e.g. only seen at team preview), else current / max in [0, 1]."""
    if mon.fainted:
        return 0.0
    if mon.current_hp is None or not mon.max_hp:
        return 1.0
    return min(1.0, max(0.0, mon.current_hp / mon.max_hp))


def side_state(mons: list) -> tuple[float, int]:
    """
    Mean HP fraction and number alive of one side's TEAM_SIZE Pokémon.

    Pokémon not in *mons* (not seen yet) count as alive at full HP. More than
    TEAM_SIZE entries (e.g. an Illusion user tracked twice) are averaged over
    all of them, so both numbers stay in range.
    """
    fracs = [hp_fraction(m) for m in mons]
    n = max(TEAM_SIZE, len(fracs))
    mean_hp = (sum(fracs) + (n - len(fracs))) / n
    fainted = min(TEAM_SIZE, sum(1 for m in mons if m.fainted))
    return mean_hp, TEAM_SIZE - fainted


class ShapedReward(SparseReward):
    """Sparse outcome plus potential-based shaping with Phi = HP and Pokémon-count difference."""

    name = "shaped"

    def __init__(self, hp_coef: float = DEFAULT_HP_COEF, alive_coef: float = DEFAULT_ALIVE_COEF):
        """
        Parameters
        ----------
        hp_coef : float
            Weight of the mean-HP-fraction difference (default: 0.25).
        alive_coef : float
            Weight of the alive-count difference over 6 (default: 0.25).
        """
        if hp_coef < 0 or alive_coef < 0 or hp_coef + alive_coef > MAX_ABS_PHI:
            raise ValueError(f"shaping coefficients must be >= 0 and sum to at most {MAX_ABS_PHI} "
                             f"(got hp {hp_coef}, alive {alive_coef})")
        self.hp_coef = hp_coef
        self.alive_coef = alive_coef

    def phi(self, battle: AbstractBattle) -> float:
        """The potential Phi(s) of *battle*'s current state, in [-MAX_ABS_PHI, MAX_ABS_PHI]."""
        our_hp, our_alive = side_state(list(battle.team.values()))
        their_hp, their_alive = side_state(list(battle.opponent_team.values()))
        value = self.hp_coef * (our_hp - their_hp) + self.alive_coef * (our_alive - their_alive) / TEAM_SIZE
        assert abs(value) <= MAX_ABS_PHI + 1e-9, f"|Phi| = {abs(value)} > {MAX_ABS_PHI}"
        return float(value)

    def on_step(self, battle: AbstractBattle) -> float:
        """Phi of the state at this decision."""
        return self.phi(battle)

    def rewards(self, aux: np.ndarray, outcome: float, gamma: float) -> np.ndarray:
        """Sparse rewards plus gamma * Phi(s_{t+1}) - Phi(s_t), with Phi after the last step = 0."""
        phi = np.asarray(aux, dtype=np.float64)
        next_phi = np.append(phi[1:], 0.0)  #Phi(terminal) = 0
        shaping = gamma * next_phi - phi
        return (super().rewards(aux, outcome, gamma) + shaping).astype(np.float32)


#Registry
REWARDS: dict[str, type[RewardFn]] = {
    "sparse": SparseReward,
    "shaped": ShapedReward,
}


def make_reward(name: str, **kwargs: float) -> RewardFn:
    """The reward function registered as *name*, built with *kwargs* (e.g. ShapedReward's coefficients)."""
    if name not in REWARDS:
        raise ValueError(f"unknown reward {name!r}; choose from {', '.join(REWARDS)}")
    return REWARDS[name](**kwargs)
