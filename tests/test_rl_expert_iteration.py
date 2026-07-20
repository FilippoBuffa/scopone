import math

import torch

from scopone.rl.expert_iteration import _play_expert_hand, collect_decisions, distill, parse_args, train
from scopone.rl.network import ActorCriticNet

import random

_TINY_ARCH = dict(hidden_dim=16, num_torso_layers=2, action_embed_dim=8, scorer_hidden_dim=8)


def test_play_expert_hand_records_well_formed_decisions():
    net = ActorCriticNet(**_TINY_ARCH)
    decisions = _play_expert_hand(net, seed=3, worlds=2, mode="value",
                                  prior_weight=2.0, rng=random.Random(3))
    # 40 mosse a mano, ma si registrano solo le decisioni con >1 azione legale
    assert 0 < len(decisions) <= 40
    for d in decisions:
        assert d.action_feats.shape[0] >= 2
        assert 0 <= d.chosen_index < d.action_feats.shape[0]
        assert math.isfinite(d.value_target)
    # i target di valore sono residui (finale - potenziale)/4: la somma dei
    # residui delle due squadre su una mano non e' vincolata, ma ogni singolo
    # target deve stare in un range di punteggio plausibile
    assert all(abs(d.value_target) <= 15.0 for d in decisions)


def test_distill_reduces_expert_cross_entropy():
    net = ActorCriticNet(**_TINY_ARCH)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    rng = random.Random(11)
    decisions = []
    for seed in range(4):
        decisions.extend(_play_expert_hand(net, seed=seed, worlds=2, mode="value",
                                           prior_weight=2.0, rng=rng))

    first = distill(net, optimizer, decisions, epochs=1)
    for _ in range(20):
        last = distill(net, optimizer, decisions, epochs=1)
    assert last["policy_loss"] < first["policy_loss"]
    assert math.isfinite(last["value_loss"])


def test_expert_iteration_end_to_end_smoke(tmp_path, monkeypatch):
    # Un round completo, sequenziale (num-workers 0), rete minuscola: il
    # ciclo raccolta -> distillazione -> eval -> checkpoint deve reggere.
    monkeypatch.setattr(
        "scopone.rl.expert_iteration.ActorCriticNet",
        lambda **kw: ActorCriticNet(**(kw or _TINY_ARCH)),
    )
    args = parse_args([
        "--rounds", "1", "--hands-per-round", "2", "--worlds", "2",
        "--mode", "value", "--num-workers", "0", "--eval-hands", "2",
        "--gate-hands", "0",  # senza gate: con 1 round di rete random il checkpoint verrebbe scartato
        "--out-dir", str(tmp_path), "--device", "cpu", "--seed", "1",
    ])
    net = train(args)
    for param in net.parameters():
        assert torch.isfinite(param).all()
    assert (tmp_path / "net_round1.pt").exists()
