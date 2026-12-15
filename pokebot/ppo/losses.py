"""
Masked policy math and the PPO update.

Illegal actions get a logit of -inf, so the policy is a distribution over legal
actions only. Products like p * log p are taken through torch.where on the mask
with log p zeroed at illegal actions first, so 0 * -inf never makes a NaN, not
even in the backward pass.

The value head is a tanh in [-1, 1]. Every run uses --value-scale (default
1.5): critic outputs are multiplied by it in GAE (buffer.compute_gae) and value
targets are divided by it here, so returns up to 1.5 (the shaped reward's
G_t - Phi(s_t)) fit, and all runs stay comparable.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from pokebot.model import PolicyValueNet

if TYPE_CHECKING:
    from pokebot.ppo.buffer import Buffer

#Constants
ADV_EPS = 1e-8  #added to the advantage std when normalizing


#Masked Math
def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log_softmax over legal actions; illegal actions get -inf. Every row needs a legal action."""
    return torch.log_softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)


def masked_entropy(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Entropy of each row of the masked distribution *logp*, shape (B,)."""
    safe = torch.where(mask, logp, torch.zeros_like(logp))
    p = torch.where(mask, safe.exp(), torch.zeros_like(logp))
    return -torch.where(mask, p * safe, torch.zeros_like(logp)).sum(-1)


def masked_kl(logp: torch.Tensor, logq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row over legal actions, shape (B,). Both are masked log-probs."""
    safe_p = torch.where(mask, logp, torch.zeros_like(logp))
    safe_q = torch.where(mask, logq, torch.zeros_like(logq))
    p = torch.where(mask, safe_p.exp(), torch.zeros_like(logp))
    return torch.where(mask, p * (safe_p - safe_q), torch.zeros_like(logp)).sum(-1)


#PPO
@dataclass
class PPOConfig:
    """Hyperparameters of one PPO update (see ppo_train.py for the flags)."""
    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    kl_coef: float = 0.0
    value_scale: float = 1.5
    ppo_epochs: int = 4
    minibatch: int = 1024
    grad_clip: float = 0.5


def batch_to_device(buf: "Buffer", idx: np.ndarray, device: torch.device | str) -> dict[str, torch.Tensor]:
    """The rows *idx* of a Buffer as tensors on *device*."""
    t = lambda a: torch.as_tensor(a[idx], device=device)  # noqa: E731
    return {
        "obs": {k: t(v) for k, v in buf.obs.items()},
        "mask": t(buf.mask),
        "action": t(buf.action).long(),
        "old_logp": t(buf.logp),
        "adv": t(buf.adv),
        "ret": t(buf.ret),
        "bc_logp": t(buf.bc_logp) if buf.bc_logp is not None else None,
    }


def ppo_loss(net: PolicyValueNet, mb: dict, cfg: PPOConfig, critic_only: bool) -> tuple[torch.Tensor, dict]:
    """
    The loss for one minibatch and its statistics (floats, plus "finite").

    Advantages are normalized within the minibatch. With *critic_only* the loss
    is the value loss alone.
    """
    logits, value = net(mb["obs"])
    logp_all = masked_log_probs(logits, mb["mask"])
    logp = logp_all.gather(-1, mb["action"].unsqueeze(-1)).squeeze(-1)
    log_ratio = logp - mb["old_logp"]
    ratio = log_ratio.exp()

    adv = mb["adv"]
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + ADV_EPS)
    surrogate = torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
    policy_loss = -surrogate.mean()
    value_loss = ((value - mb["ret"] / cfg.value_scale) ** 2).mean()
    entropy = masked_entropy(logp_all, mb["mask"]).mean()
    if mb["bc_logp"] is not None:
        kl_to_bc = masked_kl(logp_all, mb["bc_logp"], mb["mask"]).mean()
    else:
        kl_to_bc = torch.zeros((), device=logits.device)

    if critic_only:
        loss = cfg.vf_coef * value_loss
    else:
        loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy + cfg.kl_coef * kl_to_bc

    with torch.no_grad():
        stats = {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "kl_to_bc": kl_to_bc.item(),
            "approx_kl": ((ratio - 1) - log_ratio).mean().item(),
            "clip_frac": ((ratio - 1).abs() > cfg.clip).float().mean().item(),
            "ratio_dev": (ratio - 1).abs().mean().item(),
        }
    stats["finite"] = all(np.isfinite(v) for v in stats.values())
    return loss, stats


def set_critic_only(net: PolicyValueNet, critic_only: bool):
    """Freeze everything except value_head (critic warm-up), or unfreeze everything."""
    for name, p in net.named_parameters():
        p.requires_grad_(not critic_only or name.startswith("value_head."))


def ppo_update(
    net: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    buf: "Buffer",
    cfg: PPOConfig,
    rng: np.random.Generator,
    critic_only: bool = False,
    debug_dir: Path | None = None,
) -> dict:
    """
    Run cfg.ppo_epochs epochs of minibatch PPO on *buf* (a Buffer with adv/ret set).

    float32 throughout, no autocast. Raises RuntimeError if a loss isn't finite,
    after saving the offending minibatch to *debug_dir*/debug_batch.pt.

    Returns
    -------
    dict
        Means over all minibatches of the ppo_loss statistics, plus
        "ratio_dev_first" and "kl_to_bc_first" (first minibatch of the first
        epoch, before any gradient step) and "minibatch_losses" (np.ndarray).
    """
    from pokebot.ppo.buffer import minibatches

    device = next(net.parameters()).device
    net.train()
    set_critic_only(net, critic_only)
    sums, n_mb, losses, first = {}, 0, [], None
    try:
        for _ in range(cfg.ppo_epochs):
            for idx in minibatches(len(buf), cfg.minibatch, rng):
                mb = batch_to_device(buf, idx, device)
                loss, stats = ppo_loss(net, mb, cfg, critic_only)
                if not stats["finite"] or not torch.isfinite(loss):
                    path = None
                    if debug_dir is not None:
                        path = Path(debug_dir) / "debug_batch.pt"
                        torch.save({"minibatch": {k: v for k, v in mb.items()}, "stats": stats,
                                    "critic_only": critic_only}, path)
                    raise RuntimeError(f"PPO loss is not finite ({stats}); minibatch saved to {path}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                params = [p for p in net.parameters() if p.grad is not None]
                grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"PPO gradient norm is not finite ({grad_norm.item()})")
                optimizer.step()

                if first is None:
                    first = stats
                losses.append(stats["loss"])
                for k, v in stats.items():
                    if k != "finite":
                        sums[k] = sums.get(k, 0.0) + v
                n_mb += 1
    finally:
        set_critic_only(net, False)

    out = {k: v / n_mb for k, v in sums.items()}
    out["ratio_dev_first"] = first["ratio_dev"]
    out["kl_to_bc_first"] = first["kl_to_bc"]
    out["minibatch_losses"] = np.array(losses, dtype=np.float64)
    return out
