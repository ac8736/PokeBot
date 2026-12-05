import json
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pokebot import features, vocab
from pokebot.slots import NUM_TEAM_SLOTS

OBS_KEYS = list(features.SHAPES)
LABEL_KEYS = ["mask", "action", "kind", "outcome", "rating", "elo", "rated", "turn"]
ELO_BUCKETS = ["1000-1199", "1200-1399", "1400-1599", "1600-1799", "1800+"]

_CAT = {name: i for i, name in enumerate(features.POKEMON_CAT)}
_NUM = {name: i for i, name in enumerate(features.POKEMON_NUM)}
_MOVE_COLS = [_CAT[f"move{i}"] for i in range(features.MOVES_PER_POKEMON)]


def check_meta(root: Path) -> dict:
    """Read *root*/meta.json and raise if its encoder or vocab differ from the code's."""
    meta_path = root / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Build shards with scripts/bc/build_dataset.py")
    meta = json.loads(meta_path.read_text())
    if meta["encoder_version"] != features.ENCODER_VERSION:
        raise ValueError(f"Shards use encoder v{meta['encoder_version']}, the code is "
                         f"v{features.ENCODER_VERSION}. Rebuild the shards.")
    if meta["vocab_sha256"] != vocab.sha256():
        raise ValueError("Shards were built with a different vocab.json. Rebuild the shards.")
    return meta


@dataclass
class Filters:
    """Which examples to keep. None means no limit."""

    min_elo: str | None = None
    min_rating: int | None = None
    rated_only: bool = False

    def keep(self, shard) -> np.ndarray:
        n = len(shard["action"])
        keep = np.ones(n, dtype=bool)
        if self.min_elo is not None:
            starts = [b.split("-")[0].rstrip("+") for b in ELO_BUCKETS]
            keep &= shard["elo"] >= starts.index(self.min_elo)
        if self.min_rating is not None:
            keep &= shard["rating"] >= self.min_rating
        if self.rated_only:
            keep &= shard["rated"]
        return keep


def load_split(
    root: Path, split: str, filters: Filters | None = None, max_examples: int | None = None,
    keys: list[str] | None = None, verbose: bool = True,
) -> dict[str, np.ndarray]:
    """
    Every kept example of *split* as one dict of arrays (float16 / int16 as stored).

    *keys* limits which arrays are read (default: observations and labels).
    *max_examples* stops after that many, for quick runs.
    """
    filters = filters or Filters()
    keys = keys or OBS_KEYS + LABEL_KEYS
    paths = sorted((root / split).glob("shard-*.npz"))
    if not paths:
        raise FileNotFoundError(f"No shards in {root / split}")

    parts: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    total = 0
    for i, path in enumerate(paths):
        with np.load(path) as shard:
            keep = filters.keep(shard)
            if max_examples is not None:
                keep[np.flatnonzero(keep)[max_examples - total:]] = False
            for key in keys:
                parts[key].append(shard[key][keep])
            total += int(keep.sum())
        if verbose:
            print(f"\r{split}: {i + 1}/{len(paths)} shards, {total:,} examples", end="", flush=True)
        if max_examples is not None and total >= max_examples:
            break
    if verbose:
        print()

    data = {}
    for key in keys:
        data[key] = np.concatenate(parts.pop(key))
    return data


def batches(
    data: dict[str, np.ndarray], batch_size: int, device: torch.device, shuffle: bool = True,
    rng: np.random.Generator | None = None, prefetch: int = 4,
):
    """
    Yield dicts of tensors on *device*: observations as float32 / int64, plus labels.

    A background thread gathers and pins the next batches while the GPU works.
    The last partial batch is kept.
    """
    n = len(data["action"])
    order = (rng or np.random.default_rng()).permutation(n) if shuffle else np.arange(n)
    pin = device.type == "cuda"
    q: queue.Queue = queue.Queue(maxsize=prefetch)
    stop = threading.Event()

    def produce():
        try:
            for start in range(0, n, batch_size):
                if stop.is_set():
                    return
                idx = order[start:start + batch_size]
                if shuffle:
                    idx = np.sort(idx)  #sorted gathers read memory in order, a bit faster
                batch = {key: torch.from_numpy(array[idx]) for key, array in data.items()}
                if pin:
                    batch = {key: t.pin_memory() for key, t in batch.items()}
                q.put(batch)
        finally:
            q.put(None)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    try:
        while (batch := q.get()) is not None:
            out = {}
            for key, t in batch.items():
                t = t.to(device, non_blocking=True)
                if key.endswith("_num"):
                    t = t.float()
                elif key.endswith("_cat") or key in ("action", "kind", "elo", "turn", "rating"):
                    t = t.long()
                elif key == "outcome":
                    t = t.float()
                out[key] = t
            yield out
    finally:
        stop.set()
        while thread.is_alive():
            try:
                q.get_nowait()
            except queue.Empty:
                thread.join(timeout=0.1)


def hide_own_info(batch: dict[str, torch.Tensor], prob: float, generator: torch.Generator | None = None):
    """
    Hide random known info about our own team in place (open question in BC_PLAN section 8).

    For each of our 6 Pokémon, independently with probability *prob*: forget a
    known item, a known ability, and each known move of a benched Pokémon. A
    hidden value becomes UNKNOWN with its *_known flag lowered, as a replay
    shows info that was never revealed. The active Pokémon's moves are left
    alone, since its move slots, the mask and the label depend on them.
    """
    if prob <= 0:
        return
    cat, num = batch["pokemon_cat"], batch["pokemon_num"]
    own_cat, own_num = cat[:, :NUM_TEAM_SLOTS], num[:, :NUM_TEAM_SLOTS]
    shape = own_cat.shape[:2]

    def coin(*extra):
        return torch.rand(*shape, *extra, device=cat.device, generator=generator) < prob

    unknown = vocab.UNKNOWN
    for name in ("item", "ability"):
        col = _CAT[name]
        hide = coin() & (own_cat[..., col] > unknown)
        own_cat[..., col] = torch.where(hide, unknown, own_cat[..., col])
        own_num[..., _NUM[f"{name}_known"]] = torch.where(hide, 0.0, own_num[..., _NUM[f"{name}_known"]])

    moves = own_cat[..., _MOVE_COLS]
    benched = own_num[..., _NUM["active"]] < 0.5
    hide = coin(len(_MOVE_COLS)) & (moves > unknown) & benched.unsqueeze(-1)
    own_cat[..., _MOVE_COLS] = torch.where(hide, unknown, moves)
    own_num[..., _NUM["moves_known"]] -= hide.sum(-1).float() / features.MOVES_PER_POKEMON
