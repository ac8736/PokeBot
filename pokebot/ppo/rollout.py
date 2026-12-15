"""
Rollouts for PPO: a PokeBotPlayer that records its decisions, and the async
loop that plays one iteration's battles against the opponent pool.

What gets recorded, per battle, as an ordered list of steps:

    obs (copied arrays), mask, action, masked log-prob, value, rqid, aux

- Actions are always sampled from the masked distribution.
- No step when action_to_order falls back to Showdown's default (Struggle,
  Recharge, nothing legal) or when the mask is all False.
- choose_move can run twice for one decision when Showdown rejects the order:
  "[Invalid choice]" makes poke-env ask again with the same request (same
  rqid), and "[Unavailable choice]" (e.g. a move disabled by hidden info) makes
  Showdown re-send the request with "update": true and a NEW rqid. Either way
  the retry replaces the pending step instead of appending one, so the
  rejected, never-played action is not trained on. Steps are never keyed by
  turn, since one turn can hold two of our decisions (a move, then a forced
  switch after a faint or U-turn).
- Fallback steps and retries are counted (fallback_steps, repeat_requests),
  as are dropped battles (dropped_empty, dropped_unfinished).
- When a battle ends, its last step gets the terminal reward (+1 win, -1 loss,
  0 tie) and done=True. Battles with no steps, or that never finished (forfeited
  on a timeout), are dropped and counted.
"""

import asyncio
import time
from collections import Counter
from collections.abc import Callable, Coroutine
from typing import Any

import numpy as np
import torch
from poke_env.battle import AbstractBattle
from poke_env.concurrency import handle_threaded_coroutines
from poke_env.player import BattleOrder, DefaultBattleOrder, Player

from pokebot.actions import action_to_order, legal_action_mask
from pokebot.features import encode_battle
from pokebot.model import PolicyValueNet, to_tensors
from pokebot.player import PokeBotPlayer
from pokebot.ppo.losses import masked_log_probs
from pokebot.ppo.reward import RewardFn

#Constants
POLL_S = 0.5            #how often the rollout loop checks the timeout and the stop hook
FORFEIT_GRACE_S = 30.0  #how long forfeited battles get to finish before they're abandoned


#Acting
@torch.no_grad()
def policy_step(net: PolicyValueNet, obs: dict[str, np.ndarray], mask: np.ndarray) -> tuple[int, float, float]:
    """
    Sample an action from the masked policy for one observation.

    Returns
    -------
    action : int
    logp : float
        Log-probability of *action* under the masked distribution (same math as the update).
    value : float
        Raw critic output in [-1, 1].
    """
    device = next(net.parameters()).device
    logits, value = net(to_tensors(obs, device))
    logp = masked_log_probs(logits, torch.as_tensor(mask, device=device).unsqueeze(0)).squeeze(0)
    action = torch.multinomial(logp.exp(), num_samples=1).item()
    return action, logp[action].item(), value.item()


#Player
class RolloutPlayer(PokeBotPlayer):
    """
    PokeBotPlayer that samples and records every decision for PPO.

    One RolloutPlayer plays one opponent; several can share the same network.
    """

    #poke-env sometimes answers an invalid choice with a default move without
    #asking choose_move again, so the recorded step wouldn't be what was played
    DEFAULT_CHOICE_CHANCE = 0.0

    def __init__(self, *args: Any, reward_fn: RewardFn, gamma: float, opponent_name: str = "", **kwargs: Any):
        """
        Takes PokeBotPlayer's arguments (net, ...) plus the ones below; always samples.

        Parameters
        ----------
        reward_fn : RewardFn
            Turns a finished battle into per-step rewards.
        gamma : float
            Discount, passed to reward_fn.
        opponent_name : str
            Label for logging ("heuristic", "bc", ...).
        """
        kwargs["greedy"] = False
        super().__init__(*args, **kwargs)
        self.reward_fn = reward_fn
        self.gamma = gamma
        self.opponent_name = opponent_name
        self.pending: dict[str, list[dict]] = {}  #battle tag -> steps so far
        self.trajectories: list[dict] = []        #finished battles since the last drain()
        self.counts: Counter = Counter()          #won, lost, tied, dropped_*, fallback_steps, repeat_requests
        self.forfeited: set[str] = set()          #tags we gave up on; never trained on
        self.dropped: set[str] = set()            #forfeited tags already counted

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """Sample from the masked policy, record the step, and return the order."""
        start = time.perf_counter()
        obs = encode_battle(battle)
        mask = legal_action_mask(battle)
        if mask.any():
            action, logp, value = policy_step(self.net, obs, mask)
        else:
            action, logp, value = 0, 0.0, 0.0
        order = action_to_order(self, battle, action)
        self.record_step(battle, obs, mask, action, logp, value, order)
        self.decision_times_ms.append((time.perf_counter() - start) * 1000)
        return order

    def record_step(self, battle: AbstractBattle, obs: dict, mask: np.ndarray, action: int,
                    logp: float, value: float, order: BattleOrder):
        """Append, replace (a retry of the pending decision) or drop (fallback order) this decision's step."""
        request = battle.last_request or {}
        rqid = request.get("rqid")
        steps = self.pending.setdefault(battle.battle_tag, [])
        #Same rqid: poke-env asked again after [Invalid choice]. "update": Showdown
        #re-sent the request after [Unavailable choice], under a new rqid
        repeat = bool(steps) and ((rqid is not None and steps[-1]["rqid"] == rqid) or bool(request.get("update")))
        if repeat:
            self.counts["repeat_requests"] += 1

        if isinstance(order, DefaultBattleOrder) or not mask.any():
            #Showdown picks this one, so it isn't ours to learn from
            self.counts["fallback_steps"] += 1
            if repeat:
                steps.pop()
            return

        step = {
            "obs": {k: np.array(v, copy=True) for k, v in obs.items()},
            "mask": mask.copy(),
            "action": int(action),
            "logp": float(logp),
            "value": float(value),
            "rqid": rqid,
            "aux": float(self.reward_fn.on_step(battle)),
        }
        if repeat:
            steps[-1] = step
        else:
            steps.append(step)

    def _battle_finished_callback(self, battle: AbstractBattle):
        """Close the battle's trajectory with the terminal reward, or drop it."""
        tag = battle.battle_tag
        steps = self.pending.pop(tag, [])
        if tag in self.forfeited:
            if tag not in self.dropped:
                self.dropped.add(tag)
                self.counts["dropped_unfinished"] += 1
            return
        if not steps:
            self.counts["dropped_empty"] += 1
            return

        if battle.won is None:
            outcome, key = 0.0, "tied"
        elif battle.won:
            outcome, key = 1.0, "won"
        else:
            outcome, key = -1.0, "lost"
        self.counts[key] += 1
        aux = np.array([s["aux"] for s in steps], dtype=np.float32)
        dones = np.zeros(len(steps), dtype=bool)
        dones[-1] = True
        self.trajectories.append({
            "steps": steps,
            "rewards": self.reward_fn.rewards(aux, outcome, self.gamma),
            "dones": dones,
            "opponent": self.opponent_name,
            "outcome": outcome,
        })

    def drain(self) -> tuple[list[dict], Counter]:
        """Hand over the finished trajectories and counts since the last drain, and clear them."""
        trajectories, counts = self.trajectories, self.counts
        self.trajectories, self.counts = [], Counter()
        self.decision_times_ms = []
        return trajectories, counts


#Rollouts
async def _on_poke_loop(player: Player, coro: Coroutine) -> Any:
    """Run *coro* on poke-env's own event loop, where the player's state lives."""
    return await handle_threaded_coroutines(coro, player.ps_client.loop)


async def _release_slot(player: Player):
    """Free one of *player*'s concurrent-battle slots (for a battle that will never end)."""
    queue = player._battle_count_queue
    if queue.qsize() > 0:
        queue.get_nowait()
        queue.task_done()


async def abandon_unfinished(pairs: list[tuple["RolloutPlayer", Player]], grace_s: float = FORFEIT_GRACE_S) -> int:
    """
    Forfeit every unfinished battle of the learners, wait for them to end, and
    stop tracking any that still haven't, so reset_battles() works again.

    Returns the number of battles given up on. They are counted as
    dropped_unfinished and never trained on.
    """
    given_up = 0
    for learner, opponent in pairs:
        for tag, battle in list(learner.battles.items()):
            if not battle.finished:
                learner.forfeited.add(tag)
                given_up += 1
                await _on_poke_loop(learner, learner.ps_client.send_message("/forfeit", tag))
        #A challenge that was sent but never accepted would block the next one
        await _on_poke_loop(learner, learner.ps_client.send_message(f"/cancelchallenge {opponent.username}"))

    deadline = time.monotonic() + grace_s
    def unfinished() -> list[tuple[Player, str]]:
        """(player, battle tag) of every battle still running."""
        return [(p, tag) for pair in pairs for p in pair
                for tag, b in list(p.battles.items()) if not b.finished]
    while unfinished() and time.monotonic() < deadline:
        await asyncio.sleep(POLL_S)

    for player, tag in unfinished():
        if isinstance(player, RolloutPlayer):
            player.pending.pop(tag, None)
            if tag not in player.dropped:
                player.dropped.add(tag)
                player.counts["dropped_unfinished"] += 1
        player._battles.pop(tag, None)
        await _on_poke_loop(player, _release_slot(player))
    return given_up


async def run_rollout(
    pairs: list[tuple["RolloutPlayer", Player, int]],
    timeout_s: float,
    stop_check: Callable[[], bool] | None = None,
) -> bool:
    """
    Play every (learner, opponent, n_battles) at once, until all finish or *timeout_s* passes.

    On a timeout the unfinished battles are forfeited and dropped. *stop_check*
    (a test hook) is polled every POLL_S seconds; when it returns True a
    KeyboardInterrupt is raised as if Ctrl+C had been pressed.

    Returns
    -------
    bool
        True if the iteration timed out.
    """
    tasks = [asyncio.create_task(learner.battle_against(opponent, n_battles=n))
             for learner, opponent, n in pairs if n > 0]
    deadline = time.monotonic() + timeout_s
    timed_out = False
    try:
        waiting = set(tasks)
        while waiting:
            done, waiting = await asyncio.wait(waiting, timeout=POLL_S)
            for task in done:
                task.result()  #re-raise a failed battle loop
            if stop_check is not None and stop_check():
                raise KeyboardInterrupt("stop requested by the test hook")
            if waiting and time.monotonic() > deadline:
                timed_out = True
                break
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    if timed_out:
        await abandon_unfinished([(learner, opponent) for learner, opponent, _ in pairs])
    return timed_out


def reset_all(players: list[Player]):
    """reset_battles() on every player, so battle lists don't grow across iterations."""
    for player in players:
        player.reset_battles()
        if isinstance(player, PokeBotPlayer):
            #The bc opponent's timing list would otherwise grow for the whole run
            player.decision_times_ms.clear()
