import torch

from scopone.rl.features import ACTION_DIM, FULL_STATE_DIM, OBSERVATION_DIM
from scopone.rl.network import ActorCriticNet


def test_actor_logits_shape_matches_number_of_actions():
    net = ActorCriticNet()
    state_feat = torch.rand(OBSERVATION_DIM)
    action_feats = torch.rand(5, ACTION_DIM)

    logits = net.actor_logits(state_feat, action_feats)
    assert logits.shape == (5,)
    assert torch.isfinite(logits).all()


def test_actor_logits_handles_single_action():
    net = ActorCriticNet()
    state_feat = torch.rand(OBSERVATION_DIM)
    action_feats = torch.rand(1, ACTION_DIM)

    logits = net.actor_logits(state_feat, action_feats)
    assert logits.shape == (1,)


def test_value_returns_scalar():
    net = ActorCriticNet()
    full_state_feat = torch.rand(FULL_STATE_DIM)

    value = net.value(full_state_feat)
    assert value.shape == ()
    assert torch.isfinite(value)


def test_network_is_differentiable():
    net = ActorCriticNet()
    state_feat = torch.rand(OBSERVATION_DIM)
    action_feats = torch.rand(3, ACTION_DIM)
    full_state_feat = torch.rand(FULL_STATE_DIM)

    logits = net.actor_logits(state_feat, action_feats)
    value = net.value(full_state_feat)
    belief = net.belief_logits(state_feat)
    loss = logits.sum() + value + belief.sum()

    loss.backward()

    grads = [p.grad for p in net.parameters()]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)
