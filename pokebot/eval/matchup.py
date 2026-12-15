"""
Playing one matchup on a local Showdown server: every (our team, their team)
pair of a team set, a fixed number of battles per pair, in one mode.

Shared by scripts/bc_play.py (one checkpoint against the bots), scripts/run_demo.py
(the bot classes and the team-rejected watcher) and scripts/eval_matrix.py (the
evaluation matrix, Elo round robin and cost cells). Either side can be one of
poke-env's bots or a PolicyValueNet.
"""

import asyncio
import itertools
import logging
from pathlib import Path
from typing import Any

from poke_env import (
    LocalhostServerConfiguration,
    MaxBasePowerPlayer,
    RandomPlayer,
    ServerConfiguration,
    SimpleHeuristicsPlayer,
)

from poke_env.concurrency import handle_threaded_coroutines
from poke_env.player import Player

from pokebot.accounts import unique_account
from pokebot.eval.pokechamp import wilson
from pokebot.model import PolicyValueNet, load_checkpoint
from pokebot.player import PokeBotPlayer

#Constants
FORMAT = "gen9ou"
FORFEIT_GRACE_S = 10.0  #how long a cancelled matchup waits for its forfeited battles to end
OPPONENTS = {
    "random": RandomPlayer,
    "maxpower": MaxBasePowerPlayer,
    "heuristic": SimpleHeuristicsPlayer,
}


#Server
def server_configuration(port: int) -> ServerConfiguration:
    """poke-env configuration for a Showdown server on localhost:*port*."""
    return ServerConfiguration(f"ws://localhost:{port}/showdown/websocket",
                               LocalhostServerConfiguration.authentication_url)


#Teams
class TeamRejected(RuntimeError):
    """The server rejected a team; the message holds its reasons."""


class TeamRejectedWatcher(logging.Handler):
    """
    Notices when the server rejects a team.

    The server reports it as a popup, which poke-env only logs, and the
    challenge then waits forever. Catching that log line lets the caller stop and
    show the server's reasons instead of hanging.
    """

    def __init__(self):
        super().__init__()
        self.rejected = asyncio.Event()
        self.reasons = ""
        #poke-env talks to the server on its own event loop in a background
        #thread, so emit() runs on that thread. asyncio.Event isn't thread-safe,
        #so set() gets handed back to our loop
        self.loop = asyncio.get_running_loop()

    def emit(self, record: logging.LogRecord):
        """Keep the reasons of a team rejection from poke-env's log records."""
        message = record.getMessage()
        if "Your team was rejected" in message:
            #Showdown separates popup lines with "||"
            self.reasons = message.split("|popup|", 1)[-1].replace("||", "\n")
            self.loop.call_soon_threadsafe(self.rejected.set)


#Battles
async def play_battles(bot: Player, opponent: Player, n_battles: int, watcher: TeamRejectedWatcher):
    """
    Play *n_battles* between *bot* and *opponent*.

    Raises
    ------
    TeamRejected
        If the server rejects either team (the battles are cancelled first).
    """
    battles = asyncio.create_task(bot.battle_against(opponent, n_battles=n_battles))
    rejected = asyncio.create_task(watcher.rejected.wait())
    try:
        await asyncio.wait({battles, rejected}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        #Also runs when the caller is cancelled (e.g. a cell timeout), so no task is left behind
        if not battles.done():
            battles.cancel()
        rejected.cancel()
    if watcher.rejected.is_set():
        raise TeamRejected(watcher.reasons)
    battles.result()  #re-raises anything the battles raised


async def forfeit_unfinished(player: Player, rival: Player, grace_s: float = FORFEIT_GRACE_S):
    """Best effort: forfeit *player*'s unfinished battles and cancel its open challenge to *rival*."""
    loop = player.ps_client.loop
    try:
        for tag, battle in list(player.battles.items()):
            if not battle.finished:
                await handle_threaded_coroutines(player.ps_client.send_message("/forfeit", tag), loop)
        await handle_threaded_coroutines(player.ps_client.send_message(f"/cancelchallenge {rival.username}"), loop)
    except Exception:  # noqa: BLE001
        pass  #The server may already be gone; the caller fails either way
    deadline = asyncio.get_running_loop().time() + grace_s
    while any(not b.finished for b in list(player.battles.values())):
        if asyncio.get_running_loop().time() > deadline:
            break
        await asyncio.sleep(0.2)


def make_player(side: PolicyValueNet | str | Path, greedy: bool, device: str, prefix: str,
                **common: Any) -> Player:
    """
    One player for a matchup.

    Parameters
    ----------
    side : PolicyValueNet, str or Path
        A loaded network, one of OPPONENTS' names, or a checkpoint file to load on *device*.
    greedy : bool
        Mode of a network player (ignored for bots).
    device : str
        Where a checkpoint is loaded.
    prefix : str
        Username prefix for a network player; bots use their capitalised name.
    **common
        poke-env Player arguments (format, server, team, concurrency, ...).
    """
    if isinstance(side, str) and side in OPPONENTS:
        return OPPONENTS[side](unique_account(side.capitalize()), **common)
    if not isinstance(side, PolicyValueNet):
        side, _ = load_checkpoint(Path(side), device)
    return PokeBotPlayer(unique_account(prefix), net=side, device=device, greedy=greedy, **common)


async def play_matchup(
    agent: PolicyValueNet | str,
    opponent: str | Path,
    greedy: bool,
    teams: dict[str, str],
    n_per_pair: int,
    *,
    device: str = "cpu",
    concurrency: int = 8,
    server: ServerConfiguration = LocalhostServerConfiguration,
    replay_dir: Path | None = None,
    detailed: bool = False,
) -> dict:
    """
    Every (agent team, opponent team) pair against one opponent in one mode.

    Parameters
    ----------
    agent : PolicyValueNet or str
        Our side: a loaded network (account "PokeBot-xxxx") or a bot name from OPPONENTS.
    opponent : str or Path
        A bot name from OPPONENTS, or a checkpoint (account "Rival-xxxx") played in the same mode.
    greedy : bool
        Greedy (most likely action) or sampled play, for every network in the matchup.
    teams : dict[str, str]
        Team name -> team text; every ordered pair of them is played.
    n_per_pair : int
        Battles per (agent team, opponent team) pair.
    device : str
        Where an opponent checkpoint is loaded (default: "cpu").
    concurrency : int
        Battles each player plays at once (default: 8).
    server : ServerConfiguration
        The Showdown server (default: localhost:8000).
    replay_dir : Path or None
        Save every battle of the agent as an HTML replay here (default: None, no replays).
    detailed : bool
        Also return "losses", "decisions" and "ms_per_decision_warm" (the mean
        without each player's first decision, which pays for warm-up) (default: False).

    Returns
    -------
    dict
        "wins", "battles", "ties", "win_rate", "ci95" (Wilson), "avg_turns",
        "ms_per_decision" (None for a bot agent), "by_bot_team" (win rate per
        agent team) and "pairs" ("<agent team> vs <opponent team>" -> wins, battles).
    """
    first = next(iter(teams.values()))
    common = dict(battle_format=FORMAT, server_configuration=server, max_concurrent_battles=concurrency, team=first)

    replays = False
    if replay_dir is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)
        replays = str(replay_dir)
    bot = make_player(agent, greedy, device, "PokeBot", save_replays=replays, **common)
    rival = make_player(opponent, greedy, device, "Rival", **common)
    watcher = TeamRejectedWatcher()
    bot.logger.addHandler(watcher)
    rival.logger.addHandler(watcher)

    pairs = {}
    try:
        for (bot_team, bot_text), (opp_team, opp_text) in itertools.product(teams.items(), repeat=2):
            bot.update_team(bot_text)
            rival.update_team(opp_text)
            won_before, done_before = bot.n_won_battles, bot.n_finished_battles
            await play_battles(bot, rival, n_per_pair, watcher)
            pairs[f"{bot_team} vs {opp_team}"] = {
                "wins": bot.n_won_battles - won_before,
                "battles": bot.n_finished_battles - done_before,
            }
    except asyncio.CancelledError:
        #Cancelled from outside (eval_matrix's cell timeout): don't leave battles open on the server
        await asyncio.shield(forfeit_unfinished(bot, rival))
        raise

    battles = list(bot.battles.values())
    wins, n = bot.n_won_battles, bot.n_finished_battles
    lo, hi = wilson(wins, n)
    by_bot_team = {}
    for name in teams:
        w = sum(p["wins"] for k, p in pairs.items() if k.startswith(f"{name} vs "))
        b = sum(p["battles"] for k, p in pairs.items() if k.startswith(f"{name} vs "))
        by_bot_team[name] = w / b if b else float("nan")
    times = getattr(bot, "decision_times_ms", None)
    result = {
        "wins": wins, "battles": n, "ties": bot.n_tied_battles, "win_rate": wins / n if n else float("nan"),
        "ci95": [lo, hi], "avg_turns": sum(b.turn for b in battles) / len(battles),
        "ms_per_decision": sum(times) / len(times) if times else None,
        "by_bot_team": by_bot_team, "pairs": pairs,
    }
    if detailed:
        warm = times[1:] if times else []
        result.update(losses=bot.n_lost_battles, decisions=len(times) if times else 0,
                      ms_per_decision_warm=sum(warm) / len(warm) if warm else None)
    return result
