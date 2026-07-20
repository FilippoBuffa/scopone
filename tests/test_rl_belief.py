import math
import random

import numpy as np
import torch

from scopone.cards import NUM_CARDS, count, iter_cards
from scopone.engine import new_deal, observation
from scopone.rl.features import encode_full_state
from scopone.rl.network import ActorCriticNet
from scopone.rl.pimc import sample_world
from scopone.rl.ppo import belief_labels_from_full_state, ppo_update
from scopone.rl.returns import normalize_advantages, to_training_samples
from scopone.rl.selfplay import generate_selfplay_batch

_TINY_ARCH = dict(hidden_dim=16, num_torso_layers=2, action_embed_dim=8, scorer_hidden_dim=8)


def test_belief_labels_match_true_hidden_hands():
    # Le etichette estratte dal full_state_feat devono coincidere con le
    # mani nascoste vere, posto relativo per posto relativo.
    state = new_deal(seed=4)
    player = state.current_player
    feats = torch.tensor(np.stack([encode_full_state(state, player)]), dtype=torch.float32)
    labels = belief_labels_from_full_state(feats)[0]

    for relative_index, seat_offset in enumerate((1, 2, 3)):
        seat = (player + seat_offset) % 4
        for card in iter_cards(state.hands[seat]):
            assert labels[card].item() == relative_index
    # le carte del giocatore stesso sono ignorate
    for card in iter_cards(state.hands[player]):
        assert labels[card].item() == -100


def test_belief_logits_shapes():
    net = ActorCriticNet(**_TINY_ARCH)
    from scopone.rl.features import OBSERVATION_DIM

    single = net.belief_logits(torch.zeros(OBSERVATION_DIM))
    batch = net.belief_logits(torch.zeros(5, OBSERVATION_DIM))
    assert single.shape == (NUM_CARDS, 3)
    assert batch.shape == (5, NUM_CARDS, 3)


def test_ppo_update_with_belief_loss_is_finite_and_reported():
    net = ActorCriticNet(**_TINY_ARCH)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    trajectories = generate_selfplay_batch(net, num_hands=3, seed=0)
    samples = to_training_samples(trajectories, gamma=0.999)
    normalize_advantages(samples)

    stats = ppo_update(net, optimizer, samples, belief_coef=0.25, epochs=2)
    assert math.isfinite(stats["belief_loss"])
    assert stats["belief_loss"] > 0.0
    for param in net.parameters():
        assert torch.isfinite(param).all()


def test_sample_world_with_belief_probs_respects_constraints():
    # Anche con un belief estremo (tutta la massa su un posto), il
    # campionamento deve rispettare le capacita' reali delle mani: la
    # partizione resta esatta.
    rng = random.Random(3)
    state = new_deal(seed=9)
    player = state.current_player
    obs = observation(state, player)

    belief = np.zeros((NUM_CARDS, 3), dtype=np.float32)
    belief[:, 0] = 1.0  # tutto sul "prossimo avversario"

    world = sample_world(obs, rng, belief_probs=belief)
    for seat in range(4):
        assert count(world.hands[seat]) == count(state.hands[seat])
    union = world.table | world.captured[0] | world.captured[1]
    for seat in range(4):
        assert world.hands[seat] & union == 0
        union |= world.hands[seat]


def test_sample_world_with_belief_biases_assignment():
    # Con belief concentrato su un posto, quel posto deve ricevere (fino a
    # capienza) le carte piu' spesso della media uniforme.
    rng = random.Random(7)
    state = new_deal(seed=11)
    player = state.current_player
    obs = observation(state, player)
    next_opponent = (player + 1) % 4

    target_card = next(iter_cards(state.hands[(player + 2) % 4]))
    belief = np.full((NUM_CARDS, 3), 1.0 / 3.0, dtype=np.float32)
    belief[target_card] = [0.98, 0.01, 0.01]  # quasi certa nel prossimo avversario

    hits = sum(
        1 for _ in range(50)
        if (sample_world(obs, rng, belief_probs=belief).hands[next_opponent] >> target_card) & 1
    )
    assert hits > 40  # uniforme darebbe ~17/50
