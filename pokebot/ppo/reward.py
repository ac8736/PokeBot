"""
Reward functions for PPO, chosen by name with ppo_train.py --reward.

A reward function sees every recorded decision (on_step, which may store one
number per step, e.g. a potential Phi(s) for shaping) and turns a finished
battle into one reward per step (rewards). Only "sparse" exists for now: +1 for
a win, -1 for a loss, 0 for a tie, all on the battle's last step.

A shaped reward is added by subclassing RewardFn and registering it in REWARDS.
Every run divides value targets by --value-scale (default 1.5), so shaped
returns up to 1.5 fit the tanh value head without changing sparse runs.
"""

import numpy as np
from poke_env.battle import AbstractBattle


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
        out = np.zeros(len(aux), dtype=np.float32)
        out[-1] = outcome
        return out


#Registry
REWARDS: dict[str, type[RewardFn]] = {
    "sparse": SparseReward,
}


def make_reward(name: str) -> RewardFn:
    """The reward function registered as *name*."""
    if name not in REWARDS:
        raise ValueError(f"unknown reward {name!r}; choose from {', '.join(REWARDS)}")
    return REWARDS[name]()
