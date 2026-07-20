"""Test del self-play parallelo. I worker girano in processi `spawn`
separati: questi test verificano il ciclo completo (dispatch, cache del
pool, raccolta traiettorie) con 2 worker e reti minuscole."""

import numpy as np
import pytest

from scopone.rl.features import ACTION_DIM, OBSERVATION_DIM
from scopone.rl.network import ActorCriticNet
from scopone.rl.parallel_selfplay import ParallelDualSelfplay

_TINY_ARCH = dict(hidden_dim=16, num_torso_layers=2, action_embed_dim=8, scorer_hidden_dim=8)


@pytest.fixture(scope="module")
def workers():
    pool = ParallelDualSelfplay(num_workers=2, arch=_TINY_ARCH)
    yield pool
    pool.close()


def test_parallel_generate_matches_expected_shapes(workers):
    net_a = ActorCriticNet(**_TINY_ARCH)
    net_b = ActorCriticNet(**_TINY_ARCH)

    trajectories_a, trajectories_b = workers.generate(
        net_a, net_b, num_hands=6, seed=42,
        pool_keys_a=[], pool_keys_b=[],
        pool_opponent_prob=0.0, heuristic_opponent_prob=0.0,
    )

    # senza mitigazione: 2 traiettorie per rete per mano
    assert len(trajectories_a) == 12
    assert len(trajectories_b) == 12
    for traj in trajectories_a + trajectories_b:
        assert len(traj.steps) == 10
        for step in traj.steps:
            assert step.state_feat.shape == (OBSERVATION_DIM,)
            assert step.action_feats.shape[1] == ACTION_DIM
            assert np.isfinite(step.reward)


def test_parallel_generate_with_pool_and_heuristic(workers):
    net_a = ActorCriticNet(**_TINY_ARCH)
    net_b = ActorCriticNet(**_TINY_ARCH)

    key_a = workers.register_pool_checkpoint(ActorCriticNet(**_TINY_ARCH))
    key_b = workers.register_pool_checkpoint(ActorCriticNet(**_TINY_ARCH))

    trajectories_a, trajectories_b = workers.generate(
        net_a, net_b, num_hands=8, seed=7,
        pool_keys_a=[key_a], pool_keys_b=[key_b],
        pool_opponent_prob=0.5, heuristic_opponent_prob=0.5,
    )

    # con mitigazione attiva alcune mani non registrano una delle due reti,
    # ma ogni traiettoria presente resta ben formata
    assert len(trajectories_a) <= 16
    assert len(trajectories_b) <= 16
    for traj in trajectories_a + trajectories_b:
        assert len(traj.steps) == 10

    # una seconda chiamata con le stesse chiavi usa la cache dei worker
    # (nessun nuovo state_dict trasmesso): deve funzionare identicamente
    trajectories_a2, _ = workers.generate(
        net_a, net_b, num_hands=4, seed=8,
        pool_keys_a=[key_a], pool_keys_b=[key_b],
        pool_opponent_prob=0.5, heuristic_opponent_prob=0.5,
    )
    assert all(len(t.steps) == 10 for t in trajectories_a2)


def test_prune_pool_removes_stale_entries(workers):
    key = workers.register_pool_checkpoint(ActorCriticNet(**_TINY_ARCH))
    assert key in workers._pool_store
    workers.prune_pool(set())
    assert key not in workers._pool_store
