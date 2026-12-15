"""
Tests for the PPO trainer (pokebot/ppo/ and scripts/ppo_train.py).

Part A (--offline, no server): masked log-prob / entropy / KL, GAE against a
hand-worked example, rqid dedupe on a fake battle, critic warm-up leaving the
policy bit-identical, resume-state round trip, the shaped reward (shaping
telescopes to -Phi(s_0) at gamma=1, Phi(terminal) = 0, the critic's targets are
shaped returns G_t - Phi(s_t), Phi on fake battles), and a GOLDEN test: one sparse
PPO update on a fixed synthetic buffer from the BC weights, compared to
tests/fixtures/ppo_sparse_golden.npz (np.allclose, rtol 1e-4, atol 1e-5). With
a CUDA GPU the same update also runs there (looser tolerance).

Part B (--online, server on localhost:8000): short ppo_train.py runs into a
temp folder: from BC (ratio ~1 and KL to BC ~0 on the first minibatch), from
scratch, interrupt + --resume + "already finished", and 1 iteration with
--device cuda if there's a GPU. --quick runs the BC one only.

Part C (--shaped, server on localhost:8000): |Phi| <= 0.5 on 200+ states
recorded from real battles (BC vs the heuristic bot), then a 64-battle
--reward shaped run from BC into a temp folder.

From the repo root:
    .venv\\Scripts\\python.exe scripts/test_ppo.py --offline
    .venv\\Scripts\\python.exe scripts/test_ppo.py --online --quick
    .venv\\Scripts\\python.exe scripts/test_ppo.py --shaped
    .venv\\Scripts\\python.exe scripts/test_ppo.py --write-golden
"""

import argparse
import asyncio
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

#Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BC_CHECKPOINT = PROJECT_ROOT / "models" / "bc" / "bc-best" / "best.pt"
GOLDEN = PROJECT_ROOT / "tests" / "fixtures" / "ppo_sparse_golden.npz"

#Lets this script import the pokebot package and ppo_train from the repo root
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from poke_env.player import DefaultBattleOrder  # noqa: E402

from pokebot import vocab  # noqa: E402
from pokebot.actions import NUM_ACTIONS  # noqa: E402
from pokebot.features import DTYPES, SHAPES  # noqa: E402
from pokebot.model import PolicyValueNet, load_checkpoint  # noqa: E402
from pokebot.ppo import rollout  # noqa: E402
from pokebot.ppo.buffer import Buffer, compute_gae, policy_log_probs  # noqa: E402
from pokebot.ppo.losses import PPOConfig, masked_entropy, masked_kl, masked_log_probs, ppo_update  # noqa: E402
from pokebot.ppo.opponents import RandomTeamBuilder, make_opponent, parse_opponents, split_battles  # noqa: E402
from pokebot.ppo.reward import MAX_ABS_PHI, ShapedReward, SparseReward, make_reward  # noqa: E402

#Constants
GOLDEN_RTOL, GOLDEN_ATOL = 1e-4, 1e-5
CUDA_RTOL, CUDA_ATOL = 1e-3, 1e-4  #GPU kernels sum in another order
GOLDEN_SEED = 1234
RATIO_DEV_MAX = 1e-3
KL_TO_BC_MAX = 1e-4
RUN_TIMEOUT_S = 900
PHI_MIN_STATES = 200  #real recorded states |Phi| is checked on


#Synthetic Data
def synthetic_obs(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """*n* random but valid encode_battle-shaped observations."""
    cat_tables = {"pokemon_cat": ["species", "items", "abilities", "types", "moves", "moves", "moves", "moves"],
                  "moves_cat": ["moves", "types"]}
    obs = {}
    for key, shape in SHAPES.items():
        if key in cat_tables:
            cols = [rng.integers(0, vocab.SIZES[t], size=(n, *shape[:-1])) for t in cat_tables[key]]
            obs[key] = np.stack(cols, axis=-1).astype(DTYPES[key])
        else:
            obs[key] = (rng.standard_normal((n, *shape)) * 0.5).astype(DTYPES[key])
    return obs


def synthetic_mask(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random legal masks with at least one legal action per row."""
    mask = rng.random((n, NUM_ACTIONS)) < 0.4
    mask[np.arange(n), rng.integers(0, NUM_ACTIONS, n)] = True
    return mask


def golden_buffer(net: PolicyValueNet, seed: int = GOLDEN_SEED) -> Buffer:
    """8 battles of 8 steps, actions sampled from *net*, alternating wins and losses."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    n_battles, length = 8, 8
    n = n_battles * length
    obs, mask = synthetic_obs(rng, n), synthetic_mask(rng, n)
    with torch.no_grad():
        logits, value = net({k: torch.as_tensor(v) for k, v in obs.items()})
        logp_all = masked_log_probs(logits, torch.as_tensor(mask))
        action = torch.multinomial(logp_all.exp(), 1, generator=gen).squeeze(-1)
        logp = logp_all.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    reward = np.zeros(n, dtype=np.float32)
    done = np.zeros(n, dtype=bool)
    for b in range(n_battles):
        reward[b * length + length - 1] = 1.0 if b % 2 == 0 else -1.0
        done[b * length + length - 1] = True
    return Buffer(obs=obs, mask=mask, action=action.numpy(), logp=logp.numpy(), value=value.numpy(),
                  reward=reward, done=done)


def golden_update(device: str) -> dict[str, np.ndarray]:
    """One sparse PPO update from the BC weights on the golden buffer; the numbers the fixture stores."""
    torch.manual_seed(GOLDEN_SEED)
    cpu_net, _ = load_checkpoint(BC_CHECKPOINT, "cpu")
    buf = golden_buffer(cpu_net)
    cfg = PPOConfig(kl_coef=0.1, value_scale=1.5, ppo_epochs=2, minibatch=16)
    buf.adv, buf.ret = compute_gae(buf.reward, buf.value, buf.done, 0.99, 0.95, cfg.value_scale)
    net, _ = load_checkpoint(BC_CHECKPOINT, device)
    buf.bc_logp = policy_log_probs(net, buf)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.0)
    stats = ppo_update(net, optimizer, buf, cfg, np.random.default_rng(GOLDEN_SEED))
    with torch.no_grad():
        logits, value = net({k: torch.as_tensor(v, device=device) for k, v in buf.obs.items()})
    return {
        "adv": buf.adv, "ret": buf.ret, "minibatch_losses": stats["minibatch_losses"],
        "means": np.array([stats[k] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "kl_to_bc",
                                              "clip_frac")]),
        "values_after": value.cpu().numpy(),
    }


#Offline Tests
def test_masked_math():
    """Log-probs, entropy and KL with 1 and with 14 legal actions; gradients finite with a partial mask."""
    torch.manual_seed(0)
    logits = torch.randn(2, NUM_ACTIONS, dtype=torch.float32)
    other = torch.randn(2, NUM_ACTIONS, dtype=torch.float32)

    one = torch.zeros(2, NUM_ACTIONS, dtype=torch.bool)
    one[:, 5] = True
    logp = masked_log_probs(logits, one)
    assert torch.equal(logp[:, 5], torch.zeros(2)), "one legal action must have log-prob 0"
    assert torch.isneginf(logp[:, [i for i in range(NUM_ACTIONS) if i != 5]]).all()
    ent = masked_entropy(logp, one)
    kl = masked_kl(logp, masked_log_probs(other, one), one)
    assert torch.isfinite(ent).all() and torch.allclose(ent, torch.zeros(2)), f"entropy {ent}"
    assert torch.isfinite(kl).all() and torch.allclose(kl, torch.zeros(2)), f"kl {kl}"

    full = torch.ones(2, NUM_ACTIONS, dtype=torch.bool)
    logp, logq = masked_log_probs(logits, full), masked_log_probs(other, full)
    assert torch.allclose(logp, torch.log_softmax(logits, -1))
    expect_ent = torch.distributions.Categorical(logits=logits).entropy()
    assert torch.allclose(masked_entropy(logp, full), expect_ent, atol=1e-6)
    expect_kl = (logp.exp() * (logp - logq)).sum(-1)
    assert torch.allclose(masked_kl(logp, logq, full), expect_kl, atol=1e-6)

    #Backward through -inf entries must stay finite
    part = torch.zeros(2, NUM_ACTIONS, dtype=torch.bool)
    part[:, [0, 3, 9]] = True
    x = logits.clone().requires_grad_(True)
    lp = masked_log_probs(x, part)
    (masked_entropy(lp, part).sum() + masked_kl(lp, masked_log_probs(other, part), part).sum()
     + lp[:, 3].sum()).backward()
    assert torch.isfinite(x.grad).all(), f"non-finite gradient {x.grad}"
    print("  masked math: ok (1 legal, 14 legal, finite gradients)")


def test_gae():
    """4 steps, done after step 1 and step 3, against hand-worked numbers at value scale 1 and 1.5."""
    rewards = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32)
    values = np.array([0.5, 0.2, -0.1, 0.3], dtype=np.float32)
    dones = np.array([False, True, False, True])
    gamma, lam = 0.9, 0.8
    #By hand: A3 = -1 - s*.3; A2 = .9*s*.3 + s*.1 + .72*A3; A1 = 1 - s*.2; A0 = .9*s*.2 - s*.5 + .72*A1
    expected = {
        1.0: ([0.256, 0.8, -0.566, -1.3], [0.756, 1.0, -0.666, -1.0]),
        1.5: ([0.024, 0.7, -0.489, -1.45], [0.774, 1.0, -0.639, -1.0]),
    }
    for scale, (adv_hand, ret_hand) in expected.items():
        adv, ret = compute_gae(rewards, values, dones, gamma, lam, scale)
        assert np.allclose(adv, adv_hand, atol=1e-6), f"scale {scale}: advantages {adv} != {adv_hand}"
        assert np.allclose(ret, ret_hand, atol=1e-6), f"scale {scale}: returns {ret} != {ret_hand}"
    print("  GAE: ok (hand-worked, value scale 1 and 1.5)")


def test_rqid_dedupe():
    """Repeat rqid replaces, a fallback order removes, two decisions in one turn give two steps, outcomes."""
    rng = np.random.default_rng(0)
    obs = {k: v[0] for k, v in synthetic_obs(rng, 1).items()}
    state = {"mask": None, "default": False}
    originals = (rollout.encode_battle, rollout.legal_action_mask, rollout.action_to_order)
    rollout.encode_battle = lambda battle: obs
    rollout.legal_action_mask = lambda battle: state["mask"]
    rollout.action_to_order = lambda player, battle, action: (
        DefaultBattleOrder() if state["default"] else SimpleNamespace(message=f"/choose {action}"))
    try:
        player = rollout.RolloutPlayer(start_listening=False, net=PolicyValueNet(), reward_fn=SparseReward(),
                                       gamma=0.99, opponent_name="fake")
        battle = SimpleNamespace(battle_tag="battle-1", turn=5, won=None, last_request={})

        def decide(rqid: int, legal: list[int], default: bool = False, update: bool = False) -> list[dict]:
            """Decide once on the fake battle with this request id and legal actions; returns its pending steps."""
            mask = np.zeros(NUM_ACTIONS, dtype=bool)
            mask[legal] = True
            state["mask"], state["default"] = mask, default
            battle.last_request = {"rqid": rqid, **({"update": True} if update else {})}
            player.choose_move(battle)
            return player.pending.get(battle.battle_tag, [])

        steps = decide(1, [3])
        assert len(steps) == 1 and steps[0]["action"] == 3
        steps = decide(1, [9])  #Showdown asked again for the same request
        assert len(steps) == 1 and steps[0]["action"] == 9, "a repeated rqid must replace the step"
        steps = decide(2, [10])  #same turn 5: forced switch after a faint
        assert len(steps) == 2 and steps[1]["action"] == 10, "two decisions in one turn must give two steps"
        steps = decide(3, [0])
        assert len(steps) == 3
        steps = decide(3, [0], default=True)  #retry fell back to Showdown's default
        assert len(steps) == 2, "a fallback for a pending rqid must remove its step"
        steps = decide(4, [], default=True)  #nothing legal
        assert len(steps) == 2, "an all-False mask must not be recorded"
        steps = decide(5, [1])
        assert len(steps) == 3
        steps = decide(6, [2], update=True)  #[Unavailable choice]: re-sent request, new rqid, "update"
        assert len(steps) == 3 and steps[2]["action"] == 2 and steps[2]["rqid"] == 6, \
            "an updated request must replace the rejected step, not add one"
        assert all(np.isfinite(s["logp"]) and s["logp"] <= 0 for s in steps)

        battle.won = True
        player._battle_finished_callback(battle)
        trajs, counts = player.drain()
        assert len(trajs) == 1 and counts["won"] == 1
        assert [s["action"] for s in trajs[0]["steps"]] == [9, 10, 2]
        assert trajs[0]["rewards"].tolist() == [0.0, 0.0, 1.0] and trajs[0]["dones"].tolist() == [False, False, True]
        assert counts["repeat_requests"] == 3 and counts["fallback_steps"] == 2, counts

        #A tie, a battle with no steps, and a forfeited one
        tie = SimpleNamespace(battle_tag="battle-2", turn=1, won=None, last_request={})
        battle = tie
        decide(1, [2])
        player._battle_finished_callback(tie)
        player._battle_finished_callback(SimpleNamespace(battle_tag="battle-3", won=True))
        battle = SimpleNamespace(battle_tag="battle-4", turn=1, won=False, last_request={})
        decide(1, [2])
        player.forfeited.add("battle-4")
        player._battle_finished_callback(battle)
        trajs, counts = player.drain()
        assert len(trajs) == 1 and trajs[0]["rewards"].tolist() == [0.0] and counts["tied"] == 1
        assert counts["dropped_empty"] == 1 and counts["dropped_unfinished"] == 1, counts
    finally:
        rollout.encode_battle, rollout.legal_action_mask, rollout.action_to_order = originals
    print("  rqid dedupe: ok (replace on same rqid or update, remove on fallback, 2 steps in one turn, "
          "counts, win/tie/dropped)")


def test_critic_warmup():
    """A critic-only update changes only value_head: policy logits and every other weight bit-identical."""
    torch.manual_seed(0)
    net, _ = load_checkpoint(BC_CHECKPOINT, "cpu")
    buf = golden_buffer(net, seed=7)
    buf.adv, buf.ret = compute_gae(buf.reward, buf.value, buf.done, 0.99, 0.95, 1.5)
    buf.bc_logp = policy_log_probs(net, buf)
    fixed = {k: torch.as_tensor(v) for k, v in buf.obs.items()}
    with torch.no_grad():
        logits_before, value_before = net(fixed)
    weights_before = {k: v.clone() for k, v in net.state_dict().items()}
    #Weight decay on, so a frozen parameter that still got stepped would show
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
    ppo_update(net, optimizer, buf, PPOConfig(kl_coef=0.1, minibatch=16), np.random.default_rng(0),
               critic_only=True)
    with torch.no_grad():
        logits_after, value_after = net(fixed)
    assert torch.equal(logits_before, logits_after), "critic warm-up changed the policy logits"
    for k, v in net.state_dict().items():
        if not k.startswith("value_head."):
            assert torch.equal(v, weights_before[k]), f"critic warm-up changed {k}"
    assert not torch.equal(value_before, value_after), "critic warm-up didn't move the value head"
    assert all(p.requires_grad for p in net.parameters()), "parameters left frozen after warm-up"
    print("  critic warm-up: ok (only value_head changed, logits bit-identical, value moved)")


def test_resume_state():
    """save_run_state / load_run_state restore weights, optimizer and every RNG exactly."""
    import ppo_train

    args = SimpleNamespace(budget_battles=1000, kl_coef=0.1, kl_coef_final=0.02)
    assert ppo_train.kl_coef_at(0, args) == 0.1 and abs(ppo_train.kl_coef_at(500, args) - 0.06) < 1e-12
    assert abs(ppo_train.kl_coef_at(1000, args) - 0.02) < 1e-12

    def fresh() -> tuple[PolicyValueNet, torch.optim.Optimizer, np.random.Generator, dict[str, RandomTeamBuilder]]:
        """A seeded network, optimizer, numpy RNG and team builders, the same every call."""
        torch.manual_seed(3)
        net = PolicyValueNet()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        builders = {"ours": RandomTeamBuilder.from_set("train", 11), "theirs": RandomTeamBuilder.from_set("train", 12)}
        return net, opt, np.random.default_rng(5), builders

    net, opt, np_rng, builders = fresh()
    #One optimizer step, so the optimizer has state to restore
    obs = {k: torch.as_tensor(v) for k, v in synthetic_obs(np.random.default_rng(0), 4).items()}
    net(obs)[1].sum().backward()
    opt.step()
    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(4)
    np_rng.random(3)
    builders["ours"].yield_team()
    progress = {"iteration": 7, "battles_done": 1792, "seconds": 123.5, "kl_coef": 0.08}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "last.pt"
        ppo_train.save_run_state(path, net, opt, progress, ppo_train.rng_states(np_rng, builders), {"x": 1}, False)

        def draws() -> tuple:
            """The next value of every RNG a resumed run must restore."""
            return (random.random(), np.random.random(), torch.rand(1).item(), np_rng.random(),
                    builders["ours"].yield_team(), builders["theirs"].yield_team())
        expected = draws()

        net2, opt2, np_rng2, builders2 = fresh()
        np_rng, builders = np_rng2, builders2
        got_progress = ppo_train.load_run_state(path, net2, opt2, np_rng2, builders2)
        assert got_progress == progress, got_progress
        assert draws() == expected, "RNG states didn't round-trip"
        for (k, a), b in zip(net.state_dict().items(), net2.state_dict().values()):
            assert torch.equal(a, b), f"weights differ at {k}"
        s1, s2 = opt.state_dict()["state"], opt2.state_dict()["state"]
        assert s1.keys() == s2.keys() and all(torch.equal(s1[i]["exp_avg"], s2[i]["exp_avg"]) for i in s1)
    print("  resume state: ok (weights, optimizer, RNGs, KL schedule)")


def test_opponents():
    """Opponent spec parsing and the battle split."""
    pool = parse_opponents("heuristic:0.4,maxpower:0.2,random:0.1,bc:0.3")
    assert [n for n, _ in pool] == ["heuristic", "maxpower", "random", "bc"]
    assert abs(sum(w for _, w in pool) - 1) < 1e-12
    assert split_battles(256, [w for _, w in pool]) == [102, 51, 26, 77]
    assert sum(split_battles(32, [w for _, w in pool])) == 32
    for bad in ("heuristic", "foo:1", "random:0", "random:1,random:1"):
        try:
            parse_opponents(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse_opponents accepted {bad!r}")
    print("  opponents: ok")


def fake_battle(ours: list[tuple[float | None, bool]], theirs: list[tuple[float | None, bool]]) -> SimpleNamespace:
    """A battle-like object with teams of (hp fraction or None for unknown, fainted) Pokémon."""
    def mons(side: list[tuple[float | None, bool]]) -> dict[str, SimpleNamespace]:
        """Fake team of one side from (HP fraction, fainted) pairs."""
        return {f"p{i}": SimpleNamespace(current_hp=None if hp is None else round(hp * 100),
                                         max_hp=None if hp is None else 100, fainted=fnt)
                for i, (hp, fnt) in enumerate(side)}
    return SimpleNamespace(team=mons(ours), opponent_team=mons(theirs))


def test_shaped_reward():
    """Shaping telescopes to -Phi(s_0) at gamma=1, Phi(terminal) = 0, returns are G_t - Phi(s_t), Phi on fakes."""
    rng = np.random.default_rng(0)
    shaped, sparse = ShapedReward(), SparseReward()
    assert isinstance(make_reward("shaped"), ShapedReward) and make_reward("sparse").on_step(None) == 0.0

    trajectories = []
    for length in (1, 2, 7, 40):
        for outcome in (1.0, -1.0, 0.0):
            phi = rng.uniform(-MAX_ABS_PHI, MAX_ABS_PHI, length).astype(np.float32)
            #gamma = 1: the shaping terms of a whole battle sum to -Phi(s_0)
            terms = shaped.rewards(phi, outcome, 1.0) - sparse.rewards(phi, outcome, 1.0)
            assert abs(terms.sum() + phi[0]) < 1e-5, f"shaping sums to {terms.sum()}, not -Phi(s_0) = {-phi[0]}"
            #Phi(terminal) = 0: the last step's shaping is -Phi(s_last) only, whatever gamma
            for gamma in (1.0, 0.99, 0.5):
                last = shaped.rewards(phi, outcome, gamma)[-1]
                assert abs(last - (outcome - phi[-1])) < 1e-6, f"last reward {last} != outcome - Phi(s_last)"
            r = shaped.rewards(phi, outcome, 0.99)
            dones = np.zeros(length, dtype=bool)
            dones[-1] = True
            steps = [{"obs": {"x": np.zeros(1, dtype=np.float32)}, "mask": np.ones(NUM_ACTIONS, dtype=bool),
                      "action": 0, "logp": 0.0, "value": 0.0} for _ in range(length)]
            trajectories.append({"steps": steps, "rewards": r, "dones": dones, "phi": phi, "outcome": outcome})

    #The critic's targets (GAE returns, lambda = 1, zero values) are the SHAPED returns G_t - Phi(s_t),
    #which stay within 1 + MAX_ABS_PHI = the value scale
    buf = Buffer.from_trajectories(trajectories)
    _, ret = compute_gae(buf.reward, buf.value, buf.done, 0.99, 1.0, 1.5)
    expected = np.concatenate([t["outcome"] * 0.99 ** np.arange(len(t["phi"]) - 1, -1, -1) - t["phi"]
                               for t in trajectories])
    assert np.allclose(ret, expected, atol=1e-5), f"returns differ by {np.abs(ret - expected).max():.3g}"
    assert np.abs(ret).max() <= 1 + MAX_ABS_PHI + 1e-6

    #Phi on fake battles: equal sides, extremes, unseen and unknown-HP opponents at full HP, Illusion duplicates
    full = [(1.0, False)] * 6
    dead = [(0.0, True)] * 6
    assert shaped.phi(fake_battle(full, full)) == 0.0
    assert shaped.phi(fake_battle(full, [])) == 0.0, "unseen opponents must count as alive at full HP"
    assert shaped.phi(fake_battle(full, [(None, False)] * 6)) == 0.0, "unknown HP must count as full"
    assert abs(shaped.phi(fake_battle(dead, [])) + MAX_ABS_PHI) < 1e-9
    assert abs(shaped.phi(fake_battle(full, dead)) - MAX_ABS_PHI) < 1e-9
    half = shaped.phi(fake_battle([(0.5, False)] * 3 + [(0.0, True)] * 3, [(1.0, False)]))
    assert abs(half - (0.25 * (0.25 - 1.0) + 0.25 * (3 - 6) / 6)) < 1e-9, half
    assert abs(shaped.phi(fake_battle(full, dead + [(0.0, True)]))) <= MAX_ABS_PHI, "7 entries must stay bounded"
    for bad in ((0.4, 0.2), (-0.1, 0.1)):
        try:
            ShapedReward(*bad)
        except ValueError:
            continue
        raise AssertionError(f"ShapedReward accepted coefficients {bad}")
    print("  shaped reward: ok (sums to -Phi(s_0) at gamma=1, Phi(terminal)=0, returns G_t - Phi(s_t) "
          "within 1.5, Phi on fake battles)")


def test_golden():
    """One sparse PPO update matches the saved fixture (and, with a GPU, matches on CUDA too)."""
    if not GOLDEN.exists():
        raise AssertionError(f"{GOLDEN} is missing; create it with --write-golden")
    golden = np.load(GOLDEN)
    got = golden_update("cpu")
    for key, value in got.items():
        assert np.allclose(value, golden[key], rtol=GOLDEN_RTOL, atol=GOLDEN_ATOL), (
            f"golden {key} differs: max abs diff {np.abs(value - golden[key]).max():.3g}")
    print("  golden sparse update (cpu): ok")
    if torch.cuda.is_available():
        got = golden_update("cuda")
        for key, value in got.items():
            assert np.allclose(value, golden[key], rtol=CUDA_RTOL, atol=CUDA_ATOL), (
                f"golden {key} differs on cuda: max abs diff {np.abs(value - golden[key]).max():.3g}")
        print("  golden sparse update (cuda): ok")


def run_offline():
    """Part A."""
    torch.set_num_threads(4)
    print("Part A: offline")
    for test in (test_masked_math, test_gae, test_rqid_dedupe, test_critic_warmup, test_resume_state,
                 test_opponents, test_shaped_reward, test_golden):
        test()
    print("All PPO offline tests passed.")


#Online Tests
def train(out: Path, run: str, *extra: str, env: dict | None = None) -> subprocess.CompletedProcess:
    """Run ppo_train.py into *out* and echo its output."""
    cmd = [sys.executable, "scripts/ppo_train.py", "--run", run, "--out", str(out), "--opponents", "random:1",
           "--budget-battles", "64", "--battles-per-iter", "32", *extra]
    print(f"  $ {' '.join(cmd[1:])}", flush=True)
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, env=full_env, timeout=RUN_TIMEOUT_S, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in result.stdout.splitlines() if " - WARNING - " not in l]
    print("\n".join(f"    {l}" for l in lines[-12:]), flush=True)
    return result


def log_rows(run_dir: Path) -> list[dict]:
    """The rows of a run's log.csv."""
    with open(run_dir / "log.csv", newline="") as f:
        return list(csv.DictReader(f))


def check_finished(run_dir: Path, iterations: int) -> list[dict]:
    """config.json says finished, log has *iterations* rows numbered 0.., best.pt loads."""
    assert json.loads((run_dir / "config.json").read_text())["finished"] is True
    rows = log_rows(run_dir)
    assert [int(r["iteration"]) for r in rows] == list(range(iterations)), [r["iteration"] for r in rows]
    load_checkpoint(run_dir / "best.pt")
    return rows


def run_online(quick: bool):
    """Part B."""
    print("Part B: online (server on localhost:8000)")
    runs_before = set((PROJECT_ROOT / "results" / "runs").glob("*"))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)

        #1. From BC: iteration 1 critic only, iteration 2 a full update
        r = train(out, "smoke", "--init", "models/bc/bc-best/best.pt", "--critic-warmup-iters", "1")
        assert r.returncode == 0, f"BC smoke run failed (exit {r.returncode})"
        rows = check_finished(out / "smoke", 2)
        assert [r_["critic_only"] for r_ in rows] == ["1", "0"]
        import ppo_train
        defaults = ppo_train.parse_args(["--run", "x", "--init", str(BC_CHECKPOINT)])
        assert [float(r_["lr"]) for r_ in rows] == [defaults.critic_warmup_lr, defaults.lr], \
            "warm-up must use --critic-warmup-lr, then --lr"
        for row in rows:
            assert float(row["ratio_dev_first"]) < RATIO_DEV_MAX, f"mean |ratio-1| {row['ratio_dev_first']}"
            assert abs(float(row["kl_to_bc_first"])) < KL_TO_BC_MAX, f"kl_to_bc {row['kl_to_bc_first']}"
        print("  from BC: ok (2 iterations, warm-up lr then --lr, ratio ~1 and KL to BC ~0 on the first minibatch)")

        if not quick:
            #2. From scratch
            r = train(out, "smoke-scratch")
            assert r.returncode == 0, f"scratch smoke run failed (exit {r.returncode})"
            rows = check_finished(out / "smoke-scratch", 2)
            assert all(row["critic_only"] == "0" and float(row["ratio_dev_first"]) < RATIO_DEV_MAX for row in rows)
            print("  from scratch: ok")

            #3. Interrupt during iteration 2, resume, then "already finished"
            args = ("--init", "models/bc/bc-best/best.pt", "--critic-warmup-iters", "1")
            r = train(out, "smoke-resume", *args, env={"POKEBOT_PPO_INTERRUPT": "1"})
            assert r.returncode != 0 and "wrote" in r.stdout and "(iteration 1)" in r.stdout, \
                "the interrupted run should stop and write last.pt at iteration 1"
            assert len(log_rows(out / "smoke-resume")) == 1
            r = train(out, "smoke-resume", *args, "--resume")
            assert r.returncode == 0 and "Resuming smoke-resume at iteration 2/2" in r.stdout, "resume failed"
            check_finished(out / "smoke-resume", 2)
            r = train(out, "smoke-resume", *args, "--resume")
            assert r.returncode == 0 and "already finished" in r.stdout
            print("  interrupt + resume: ok")

            #4. Update on the GPU
            if torch.cuda.is_available():
                r = train(out, "smoke-cuda", "--init", "models/bc/bc-best/best.pt", "--critic-warmup-iters", "0",
                          "--device", "cuda", "--budget-battles", "32")
                assert r.returncode == 0, f"cuda smoke run failed (exit {r.returncode})"
                rows = check_finished(out / "smoke-cuda", 1)
                assert float(rows[0]["ratio_dev_first"]) < RATIO_DEV_MAX
                assert abs(float(rows[0]["kl_to_bc_first"])) < KL_TO_BC_MAX
                print("  cuda update: ok")
            else:
                print("  cuda update: skipped (no GPU)")

    assert set((PROJECT_ROOT / "results" / "runs").glob("*")) == runs_before, \
        "a smoke run outside checkpoints/ppo copied files to results/runs"
    print("All PPO online tests passed.")


#Shaped Tests
def phi_on_real_states(min_states: int = PHI_MIN_STATES) -> np.ndarray:
    """Play BC (sampling) against the heuristic bot on port 8000 until *min_states* steps are recorded; their Phi."""
    import ppo_train
    from pokebot.accounts import unique_account

    bc_net, _ = load_checkpoint(BC_CHECKPOINT, "cpu")
    common = dict(battle_format=ppo_train.FORMAT, server_configuration=ppo_train.server_configuration(8000),
                  max_concurrent_battles=4)
    player = rollout.RolloutPlayer(account_configuration=unique_account("PhiTest"), net=bc_net,
                                   reward_fn=ShapedReward(), gamma=0.99, opponent_name="heuristic",
                                   team=RandomTeamBuilder.from_set("train", 1), **common)
    opponent = make_opponent("heuristic", None, account_configuration=unique_account("Heuristic"),
                             team=RandomTeamBuilder.from_set("train", 2), **common)
    trajectories = []
    for _ in range(10):
        asyncio.run(player.battle_against(opponent, n_battles=4))
        trajectories += player.drain()[0]
        if sum(len(t["steps"]) for t in trajectories) >= min_states:
            break
    phi = np.array([s["aux"] for t in trajectories for s in t["steps"]], dtype=np.float64)
    assert len(phi) >= min_states, f"only {len(phi)} states recorded"
    for t in trajectories:
        aux = np.array([s["aux"] for s in t["steps"]], dtype=np.float32)
        assert abs(t["rewards"][-1] - (t["outcome"] - aux[-1])) < 1e-6, "Phi(terminal) must be 0"
    return phi


def run_shaped():
    """Part C."""
    print("Part C: shaped reward (server on localhost:8000)")
    phi = phi_on_real_states()
    assert np.abs(phi).max() <= MAX_ABS_PHI, f"|Phi| reached {np.abs(phi).max()}"
    assert np.ptp(phi) > 0, "Phi never changed over the recorded battles"
    print(f"  |Phi| <= {MAX_ABS_PHI} on {len(phi)} real states: ok "
          f"(min {phi.min():+.3f}, max {phi.max():+.3f}, mean {phi.mean():+.3f})")

    runs_before = set((PROJECT_ROOT / "results" / "runs").glob("*"))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        r = train(out, "smoke-shaped", "--init", "models/bc/bc-best/best.pt", "--reward", "shaped",
                  "--critic-warmup-iters", "1")
        assert r.returncode == 0, f"shaped smoke run failed (exit {r.returncode})"
        rows = check_finished(out / "smoke-shaped", 2)
        config = json.loads((out / "smoke-shaped" / "config.json").read_text())
        assert config["reward"] == "shaped" and config["value_scale"] == 1.5, config
        assert sum(int(row["battles"]) for row in rows) == 64
        assert [row["critic_only"] for row in rows] == ["1", "0"]
        for row in rows:
            assert float(row["ratio_dev_first"]) < RATIO_DEV_MAX, f"mean |ratio-1| {row['ratio_dev_first']}"
            assert np.isfinite(float(row["value_loss"])), row
    assert set((PROJECT_ROOT / "results" / "runs").glob("*")) == runs_before, \
        "a smoke run outside checkpoints/ppo copied files to results/runs"
    print("  64-battle --reward shaped run: ok (2 iterations, critic warm-up then full update)")
    print("All PPO shaped tests passed.")


#Entry Point
def main():
    parser = argparse.ArgumentParser(description="Tests for the PPO trainer.")
    parser.add_argument("--offline", action="store_true", help="run part A, no server (default: off)")
    parser.add_argument("--online", action="store_true", help="run part B, server on port 8000 (default: off)")
    parser.add_argument("--quick", action="store_true", help="part B: the BC-init run only (default: off)")
    parser.add_argument("--shaped", action="store_true",
                        help="run part C, Phi on real states and a shaped run, server on port 8000 (default: off)")
    parser.add_argument("--write-golden", action="store_true",
                        help=f"recompute {GOLDEN.relative_to(PROJECT_ROOT).as_posix()} on the CPU and exit "
                             "(only after an intended change to sparse PPO)")
    args = parser.parse_args()
    if args.write_golden:
        torch.set_num_threads(4)
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez(GOLDEN, **golden_update("cpu"))
        print(f"Wrote {GOLDEN}")
        return
    if not (args.offline or args.online or args.shaped):
        parser.error("give --offline, --online, --shaped or several")
    if args.offline:
        run_offline()
    if args.online:
        run_online(args.quick)
    if args.shaped:
        run_shaped()


if __name__ == "__main__":
    main()
