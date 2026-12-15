"""
The rollout buffer and generalized advantage estimation (GAE).

Rollouts produce one trajectory per finished battle: an ordered list of steps
(obs, mask, action, log-prob, value) plus per-step rewards and done flags, with
done=True on the last step. The buffer stacks them in order, so GAE can run
backward over the flat arrays, resetting at every done.
"""

from dataclasses import dataclass

import numpy as np
import torch

from pokebot.model import PolicyValueNet


#Buffer
@dataclass
class Buffer:
    """Stacked steps of many battles. adv, ret and bc_logp are filled in after collection."""
    obs: dict[str, np.ndarray]
    mask: np.ndarray    #(N, 14) bool
    action: np.ndarray  #(N,) int64
    logp: np.ndarray    #(N,) float32, masked log-prob of the action at rollout time
    value: np.ndarray   #(N,) float32, raw critic output in [-1, 1]
    reward: np.ndarray  #(N,) float32
    done: np.ndarray    #(N,) bool
    adv: np.ndarray | None = None
    ret: np.ndarray | None = None
    bc_logp: np.ndarray | None = None  #(N, 14) frozen BC policy's masked log-probs

    def __len__(self) -> int:
        return len(self.action)

    @classmethod
    def from_trajectories(cls, trajectories: list[dict]) -> "Buffer":
        """
        Stack trajectories (dicts with "steps", "rewards", "dones") in order.

        Raises ValueError if there are no steps or a trajectory doesn't end in done.
        """
        steps = [s for t in trajectories for s in t["steps"]]
        if not steps:
            raise ValueError("no steps to train on")
        for t in trajectories:
            if not t["dones"][-1]:
                raise ValueError("every trajectory must end with done=True")
        keys = steps[0]["obs"].keys()
        return cls(
            obs={k: np.stack([s["obs"][k] for s in steps]) for k in keys},
            mask=np.stack([s["mask"] for s in steps]).astype(bool),
            action=np.array([s["action"] for s in steps], dtype=np.int64),
            logp=np.array([s["logp"] for s in steps], dtype=np.float32),
            value=np.array([s["value"] for s in steps], dtype=np.float32),
            reward=np.concatenate([np.asarray(t["rewards"], dtype=np.float32) for t in trajectories]),
            done=np.concatenate([np.asarray(t["dones"], dtype=bool) for t in trajectories]),
        )


#GAE
def compute_gae(
    rewards: np.ndarray, values: np.ndarray, dones: np.ndarray,
    gamma: float, lam: float, value_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advantages and returns over concatenated trajectories.

    Critic outputs are multiplied by *value_scale*; the value after a done step
    is 0 (no bootstrap). The last step must be done.

    Returns
    -------
    advantages, returns : np.ndarray
        float32, in reward units (returns = advantages + scaled values).
    """
    n = len(rewards)
    if n and not dones[-1]:
        raise ValueError("the last step must be done")
    v = values.astype(np.float64) * value_scale
    adv = np.zeros(n, dtype=np.float64)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        nonterminal = 0.0 if dones[t] else 1.0
        next_v = v[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * next_v * nonterminal - v[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    return adv.astype(np.float32), (adv + v).astype(np.float32)


def minibatches(n: int, size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffled index chunks of at most *size* covering range(n)."""
    perm = rng.permutation(n)
    return [perm[i:i + size] for i in range(0, n, size)]


#Reference Policy
@torch.no_grad()
def policy_log_probs(net: PolicyValueNet, buf: Buffer, batch_size: int = 2048) -> np.ndarray:
    """*net*'s masked log-probs (N, 14) on every step of *buf*, e.g. for the KL to BC."""
    from pokebot.ppo.losses import masked_log_probs

    device = next(net.parameters()).device
    out = []
    for i in range(0, len(buf), batch_size):
        obs = {k: torch.as_tensor(v[i:i + batch_size], device=device) for k, v in buf.obs.items()}
        mask = torch.as_tensor(buf.mask[i:i + batch_size], device=device)
        logits, _ = net(obs)
        out.append(masked_log_probs(logits, mask).cpu().numpy())
    return np.concatenate(out)
