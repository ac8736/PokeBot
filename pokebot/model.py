"""
Policy/value network for PokeBot (v2).

Takes the arrays from features.encode_battle (with a leading batch axis):

    each of 12 Pokémon: embeddings (species, item, ability, Tera type, mean of
        its 4 moves) + its numbers  ->  shared Pokémon encoder  ->  128
    each of 4 move slots: embeddings (move, type) + its numbers
        ->  shared move encoder  ->  64
    trunk: all 12 Pokémon + 4 moves + field numbers  ->  MLP  ->  256

Heads:

    policy  14 logits. Each one scores one candidate from the trunk plus that
            candidate's own vector: move slot i (plain and Tera) for actions
            0-7, our Pokémon in team slot i for switches 8-13. A move is
            scored the same whichever slot it lands in, which matters because
            replays only know the moves a Pokémon revealed
    value   tanh, -1 = losing, +1 = winning

Ids 0 (NONE) embed to zeros.
"""

import numpy as np
import torch
from torch import nn

from pokebot import vocab
from pokebot.actions import NUM_ACTIONS
from pokebot.features import MOVE_NUM, FIELD_NUM, NUM_POKEMON, POKEMON_NUM
from pokebot.slots import NUM_MOVE_SLOTS, NUM_TEAM_SLOTS

#Constants
EMBED_DIMS = {"species": 64, "moves": 32, "items": 16, "abilities": 16, "types": 8}  #per vocab table
POKEMON_DIM = 128
MOVE_DIM = 64
TRUNK_DIMS = (1024, 512, 256)


def mlp(*dims: int) -> nn.Sequential:
    """Linear -> LayerNorm -> ReLU for each step in *dims*."""
    layers = []
    for d_in, d_out in zip(dims, dims[1:]):
        layers += [nn.Linear(d_in, d_out), nn.LayerNorm(d_out), nn.ReLU()]
    return nn.Sequential(*layers)


#Network
class PolicyValueNet(nn.Module):
    """Embeddings, per-Pokémon and per-move encoders, a trunk, and two heads."""

    def __init__(self):
        super().__init__()
        def embedding(table: str) -> nn.Embedding:
            return nn.Embedding(vocab.SIZES[table], EMBED_DIMS[table], padding_idx=vocab.NONE)

        self.species_embed = embedding("species")
        self.move_embed = embedding("moves")
        self.item_embed = embedding("items")
        self.ability_embed = embedding("abilities")
        self.type_embed = embedding("types")
        e = EMBED_DIMS
        pokemon_in = e["species"] + e["items"] + e["abilities"] + e["types"] + e["moves"] + len(POKEMON_NUM)
        move_in = e["moves"] + e["types"] + len(MOVE_NUM)
        trunk_in = NUM_POKEMON * POKEMON_DIM + NUM_MOVE_SLOTS * MOVE_DIM + len(FIELD_NUM)
        hidden = TRUNK_DIMS[-1]

        self.pokemon_encoder = mlp(pokemon_in, POKEMON_DIM, POKEMON_DIM)
        self.move_encoder = mlp(move_in, MOVE_DIM, MOVE_DIM)
        self.trunk = mlp(trunk_in, *TRUNK_DIMS)

        self.move_head = nn.Sequential(mlp(hidden + MOVE_DIM, 128), nn.Linear(128, 2))  #plain, Tera
        self.switch_head = nn.Sequential(mlp(hidden + POKEMON_DIM, 128), nn.Linear(128, 1))
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return (logits, value) for a batch.

        *obs* holds encode_battle's arrays with a leading batch axis B. Logits
        come out as (B, 14) and value as (B,) in [-1, 1].
        """
        cat, num = obs["pokemon_cat"].long(), obs["pokemon_num"]
        pokemon = torch.cat([
            self.species_embed(cat[..., 0]),
            self.item_embed(cat[..., 1]),
            self.ability_embed(cat[..., 2]),
            self.type_embed(cat[..., 3]),
            self.move_embed(cat[..., 4:]).mean(dim=-2),
            num,
        ], dim=-1)
        pokemon = self.pokemon_encoder(pokemon)  #(B, 12, POKEMON_DIM)

        moves_cat = obs["moves_cat"].long()
        moves = torch.cat([
            self.move_embed(moves_cat[..., 0]),
            self.type_embed(moves_cat[..., 1]),
            obs["moves_num"],
        ], dim=-1)
        moves = self.move_encoder(moves)  #(B, 4, MOVE_DIM)

        batch = pokemon.shape[0]
        hidden = self.trunk(torch.cat([
            pokemon.reshape(batch, -1), moves.reshape(batch, -1), obs["field_num"],
        ], dim=-1))  #(B, 256)

        #Score every candidate from the trunk plus its own vector
        expand = lambda n: hidden.unsqueeze(1).expand(-1, n, -1)  # noqa: E731
        move_logits = self.move_head(torch.cat([expand(NUM_MOVE_SLOTS), moves], dim=-1))  #(B, 4, 2)
        ours = pokemon[:, :NUM_TEAM_SLOTS]
        switch_logits = self.switch_head(torch.cat([expand(NUM_TEAM_SLOTS), ours], dim=-1))  #(B, 6, 1)

        logits = torch.cat([
            move_logits[..., 0], move_logits[..., 1], switch_logits[..., 0],
        ], dim=-1)  #(B, 14): moves 0-3, Tera 4-7, switches 8-13
        assert logits.shape[-1] == NUM_ACTIONS
        value = torch.tanh(self.value_head(hidden)).squeeze(-1)
        return logits, value


def to_tensors(obs: dict[str, np.ndarray], device, batch: bool = True) -> dict[str, torch.Tensor]:
    """encode_battle arrays as tensors on *device*, with a batch axis added if *batch*."""
    tensors = {key: torch.as_tensor(value, device=device) for key, value in obs.items()}
    return {key: t.unsqueeze(0) for key, t in tensors.items()} if batch else tensors


#Checkpoints
def save_checkpoint(path, net: PolicyValueNet, **extra):
    """Save *net*'s weights with the encoder version and vocab hash they were trained on."""
    from pokebot.features import ENCODER_VERSION
    state = {
        "model": net.state_dict(),
        "encoder_version": ENCODER_VERSION,
        "vocab_sha256": vocab.sha256(),
        **extra,
    }
    torch.save(state, path)


def load_checkpoint(path, device="cpu") -> tuple[PolicyValueNet, dict]:
    """
    A PolicyValueNet with the weights in *path*, in eval mode, plus the whole checkpoint.

    Raises if the checkpoint was trained with another encoder version or vocab.
    """
    from pokebot.features import ENCODER_VERSION
    state = torch.load(path, map_location=device, weights_only=False)
    if state["encoder_version"] != ENCODER_VERSION:
        raise ValueError(f"{path} was trained on encoder v{state['encoder_version']}, "
                         f"the code is v{ENCODER_VERSION}.")
    if state["vocab_sha256"] != vocab.sha256():
        raise ValueError(f"{path} was trained with a different vocab.json.")
    net = PolicyValueNet().to(device)
    net.load_state_dict(state["model"])
    net.eval()
    return net, state


#Acting
@torch.no_grad()  #acting only, no training, so skip gradient tracking
def act(
    net: PolicyValueNet, obs: dict[str, np.ndarray], mask: np.ndarray, greedy: bool = False
) -> tuple[int, np.ndarray, float]:
    """
    Pick an action for one observation (encode_battle's output).

    Illegal actions get a logit of -inf, so softmax gives them probability 0 and
    they can never be chosen. Samples from the probabilities by default; with
    *greedy* it always takes the most likely legal action.

    Returns
    -------
    action : int
        The chosen action number (0-13).
    probs : np.ndarray
        All 14 action probabilities.
    value : float
        The network's estimate of how good the position is, in [-1, 1].
    """
    device = next(net.parameters()).device
    logits, value = net(to_tensors(obs, device))
    logits = logits.squeeze(0)
    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=device)

    #Masking everything would give NaN probabilities, so skip the mask when
    #nothing is legal. action_to_order falls back to Showdown's default then anyway
    if mask_t.any():
        logits = logits.masked_fill(~mask_t, float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    if greedy:
        action = probs.argmax().item()
    else:
        action = torch.multinomial(probs, num_samples=1).item()
    return action, probs.cpu().numpy(), value.item()
