import math

import torch

from scopone.rl.network import ActorCriticNet
from scopone.rl.ppo import ppo_update
from scopone.rl.returns import normalize_advantages, to_training_samples
from scopone.rl.selfplay import generate_selfplay_batch
from scopone.rl.train_dual import parse_args, train as train_dual


def test_training_loop_runs_without_nans_for_a_few_iterations():
    net = ActorCriticNet(hidden_dim=16, action_embed_dim=8, scorer_hidden_dim=8)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    for iteration in range(3):
        trajectories = generate_selfplay_batch(net, num_hands=4, seed=iteration)
        samples = to_training_samples(trajectories, gamma=0.999)
        normalize_advantages(samples)

        stats = ppo_update(net, optimizer, samples, epochs=2)

        assert math.isfinite(stats["policy_loss"])
        assert math.isfinite(stats["value_loss"])
        assert math.isfinite(stats["entropy"])

    for param in net.parameters():
        assert torch.isfinite(param).all()


def test_ppo_update_empty_batch_is_a_noop():
    # Puo' capitare in train_dual.py: se per un intero batch una rete e'
    # sempre stata sostituita dal pool/euristico, non ci sono campioni per
    # quella rete in quella iterazione. Deve essere un no-op, non un crash.
    net = ActorCriticNet(hidden_dim=16, action_embed_dim=8, scorer_hidden_dim=8)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    params_before = [p.clone() for p in net.parameters()]

    stats = ppo_update(net, optimizer, [], epochs=2)

    assert stats == {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "belief_loss": 0.0}
    for before, after in zip(params_before, net.parameters()):
        assert torch.equal(before, after)


def test_dual_training_loop_runs_without_nans_for_a_few_iterations(tmp_path):
    # Su CPU entrambe le reti finiscono comunque sullo stesso device: qui si
    # verifica solo che il loop "due reti l'una contro l'altra" (con
    # mitigazione pool+euristico attiva) produca gradienti finiti, non le
    # proprieta' specifiche del multi-GPU (gia' controllate manualmente).
    args = parse_args([
        "--iterations", "3", "--hands-per-batch", "4",
        "--eval-every", "1", "--eval-hands", "4",
        "--checkpoint-dir-a", str(tmp_path / "a"),
        "--checkpoint-dir-b", str(tmp_path / "b"),
        "--device-a", "cpu", "--device-b", "cpu",
        "--pool-opponent-prob", "0.3", "--heuristic-opponent-prob", "0.3",
    ])
    net_a, net_b = train_dual(args)

    for net in (net_a, net_b):
        for param in net.parameters():
            assert torch.isfinite(param).all()

    assert (tmp_path / "a" / "net_iter3.pt").exists()
    assert (tmp_path / "b" / "net_iter3.pt").exists()
