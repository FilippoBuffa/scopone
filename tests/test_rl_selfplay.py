import numpy as np
import pytest

from scopone.rl.features import ACTION_DIM, OBSERVATION_DIM
from scopone.rl.network import ActorCriticNet
from scopone.rl.returns import (
    TrainingSample,
    discounted_returns,
    normalize_advantages,
    to_training_samples,
)
from scopone.rl.selfplay import (
    Step,
    Trajectory,
    generate_selfplay_batch,
    generate_selfplay_batch_dual,
)


def test_generate_selfplay_batch_produces_well_formed_trajectories():
    net = ActorCriticNet()
    trajectories = generate_selfplay_batch(net, num_hands=5, seed=123)

    assert len(trajectories) == 20  # 4 giocatori x 5 mani

    for traj in trajectories:
        assert len(traj.steps) == 10
        for step in traj.steps:
            assert np.isfinite(step.reward)
            assert np.isfinite(step.value)
            assert np.isfinite(step.old_log_prob)
            assert step.state_feat.shape == (OBSERVATION_DIM,)
            assert step.action_feats.shape[1] == ACTION_DIM
            assert 0 <= step.action_index < step.action_feats.shape[0]


def test_pool_opponent_prob_zero_ignores_pool():
    net = ActorCriticNet()
    pool = [ActorCriticNet()]
    trajectories = generate_selfplay_batch(
        net, num_hands=5, seed=1, opponent_pool=pool, pool_opponent_prob=0.0,
    )
    # con probabilita' 0 il pool non viene mai usato: sempre 4 traiettorie a mano
    assert len(trajectories) == 20


def test_pool_opponent_prob_one_records_only_the_live_team():
    net = ActorCriticNet()
    pool = [ActorCriticNet()]
    trajectories = generate_selfplay_batch(
        net, num_hands=5, seed=2, opponent_pool=pool, pool_opponent_prob=1.0,
    )
    # con probabilita' 1 ogni mano ha un avversario congelato su una
    # squadra: si registrano solo le traiettorie dei 2 giocatori dell'altra
    # squadra (2 per mano, 10 in totale su 5 mani).
    assert len(trajectories) == 10
    for traj in trajectories:
        assert len(traj.steps) == 10

    # entro ciascuna mano, le traiettorie registrate appartengono sempre
    # alla stessa squadra (quella "viva"), mai miste.
    for hand_start in range(0, len(trajectories), 2):
        players = {trajectories[hand_start].player, trajectories[hand_start + 1].player}
        teams = {p % 2 for p in players}
        assert teams == {0} or teams == {1}


def test_selfplay_dense_rewards_telescope_exactly_to_final_score():
    # Il reward denso deve telescopare ESATTAMENTE al punteggio reale della
    # mano, inclusa la regola delle carte rimaste in tavola all'ultima presa
    # (il potenziale salta a ogni cambio di ultima-squadra-prendente, e
    # l'assegnazione vera avviene solo sull'ultima giocata): la somma dei
    # reward della squadra 0 deve coincidere con (punti0-punti1)/4 calcolato
    # da score_hand sullo stato terminale REALE della stessa mano.
    from scopone.rl.selfplay import play_one_hand
    from scopone.scoring import score_hand

    net = ActorCriticNet()
    for seed in range(5):
        trajectories, final_state = play_one_hand(net, seed=seed, return_final_state=True)
        breakdown = score_hand(final_state)
        expected_team0 = (breakdown.points[0] - breakdown.points[1]) / 4.0

        total_team0 = sum(
            step.reward for traj in trajectories if traj.player % 2 == 0
            for step in traj.steps
        )
        total_team1 = sum(
            step.reward for traj in trajectories if traj.player % 2 == 1
            for step in traj.steps
        )
        assert total_team0 == pytest.approx(expected_team0)
        assert total_team1 == pytest.approx(-expected_team0)


def test_selfplay_dense_rewards_sum_to_zero_sum_between_teams():
    # Il reward denso (potential-based) e' costruito in modo che la SOMMA
    # dei reward di una squadra su tutta la mano coincida col reward
    # terminale di prima (telescopico): deve restare zero-sum tra le due
    # squadre esattamente come lo era il vecchio reward sparso.
    net = ActorCriticNet()
    trajectories = generate_selfplay_batch(net, num_hands=5, seed=7)

    for hand_start in range(0, len(trajectories), 4):
        hand_trajs = trajectories[hand_start:hand_start + 4]
        team_totals = {0: 0.0, 1: 0.0}
        for traj in hand_trajs:
            team = traj.player % 2
            team_totals[team] += sum(step.reward for step in traj.steps)
        assert team_totals[0] == pytest.approx(-team_totals[1])


def test_generate_selfplay_batch_dual_no_mitigation_both_teams_always_live():
    # Con pool/heuristic prob a 0, entrambe le squadre sono sempre "vive":
    # ogni mano produce 2 traiettorie per ciascuna rete. Quale rete gioca
    # quale squadra e' estratto a caso ad ogni mano, quindi non si assume
    # nulla sulla parita' dei player; si verifica invece che, mano per mano,
    # le due traiettorie di una stessa rete siano della stessa squadra e che
    # le due reti giochino squadre opposte.
    net_a = ActorCriticNet()
    net_b = ActorCriticNet()
    num_hands = 20
    trajectories_a, trajectories_b = generate_selfplay_batch_dual(
        net_a, net_b, num_hands=num_hands, seed=11,
    )
    assert len(trajectories_a) == 2 * num_hands
    assert len(trajectories_b) == 2 * num_hands

    teams_seen_by_a = set()
    for hand in range(num_hands):
        pair_a = trajectories_a[2 * hand:2 * hand + 2]
        pair_b = trajectories_b[2 * hand:2 * hand + 2]
        team_a = {traj.player % 2 for traj in pair_a}
        team_b = {traj.player % 2 for traj in pair_b}
        assert len(team_a) == 1  # stessa squadra per i 2 giocatori di net_a
        assert len(team_b) == 1
        assert team_a != team_b  # squadre opposte tra le due reti
        teams_seen_by_a |= team_a
        for traj in pair_a + pair_b:
            assert len(traj.steps) == 10

    # su 20 mani, net_a deve aver giocato entrambe le squadre (deterministico
    # dato il seed; se fallisse, la randomizzazione delle squadre e' rotta)
    assert teams_seen_by_a == {0, 1}


def test_generate_selfplay_batch_dual_prob_one_records_nothing():
    # Con heuristic_opponent_prob=1.0 entrambe le squadre sono sempre
    # sostituite dal bot euristico: nessuna traiettoria registrata per
    # nessuna delle due reti.
    net_a = ActorCriticNet()
    net_b = ActorCriticNet()
    trajectories_a, trajectories_b = generate_selfplay_batch_dual(
        net_a, net_b, num_hands=5, seed=12, heuristic_opponent_prob=1.0,
    )
    assert trajectories_a == []
    assert trajectories_b == []


def test_generate_selfplay_batch_dual_mitigation_uses_own_pool():
    # Con pool_opponent_prob=1.0 (e nessun euristico) entrambe le squadre
    # sono sempre sostituite da un checkpoint del proprio pool: idem, niente
    # traiettorie registrate.
    net_a = ActorCriticNet()
    net_b = ActorCriticNet()
    pool_a = [ActorCriticNet()]
    pool_b = [ActorCriticNet()]
    trajectories_a, trajectories_b = generate_selfplay_batch_dual(
        net_a, net_b, num_hands=5, seed=13,
        pool_a=pool_a, pool_b=pool_b, pool_opponent_prob=1.0,
    )
    assert trajectories_a == []
    assert trajectories_b == []


def test_generate_selfplay_batch_dual_dense_rewards_sum_to_zero_sum_between_teams():
    # Stessa proprieta' telescopica del self-play a rete singola, verificata
    # qui sulle due reti live contrapposte (nessuna mitigazione, cosi' ogni
    # mano ha entrambe le squadre vive e quindi entrambe le somme confrontabili).
    net_a = ActorCriticNet()
    net_b = ActorCriticNet()
    trajectories_a, trajectories_b = generate_selfplay_batch_dual(
        net_a, net_b, num_hands=5, seed=14,
    )
    total_a = sum(step.reward for traj in trajectories_a for step in traj.steps)
    total_b = sum(step.reward for traj in trajectories_b for step in traj.steps)
    assert total_a == pytest.approx(-total_b)


def test_discounted_returns_only_last_reward():
    rewards = [0.0, 0.0, 0.0, 2.0]
    gamma = 0.9
    returns = discounted_returns(rewards, gamma)

    assert returns[-1] == pytest.approx(2.0)
    assert returns[-2] == pytest.approx(2.0 * 0.9)
    assert returns[0] == pytest.approx(2.0 * 0.9 ** 3)


def test_to_training_samples_computes_returns_and_advantages():
    step0 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=0.5, reward=0.0)
    step1 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=1.0, reward=2.0)
    traj = Trajectory(player=0, steps=[step0, step1])

    samples = to_training_samples([traj], gamma=0.9)

    assert len(samples) == 2
    assert samples[1].return_ == pytest.approx(2.0)
    assert samples[1].advantage == pytest.approx(2.0 - 1.0)
    assert samples[0].return_ == pytest.approx(2.0 * 0.9)
    assert samples[0].advantage == pytest.approx(2.0 * 0.9 - 0.5)


def test_gae_lambda_one_matches_pure_montecarlo():
    # Con lambda=1 GAE deve collassare esattamente sul ritorno Montecarlo
    # scontato con vantaggio = ritorno - valore (comportamento storico).
    step0 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=0.5, reward=1.0)
    step1 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=1.0, reward=2.0)
    traj = Trajectory(player=0, steps=[step0, step1])

    samples = to_training_samples([traj], gamma=0.9, gae_lambda=1.0)

    assert samples[1].return_ == pytest.approx(2.0)
    assert samples[1].advantage == pytest.approx(2.0 - 1.0)
    assert samples[0].return_ == pytest.approx(1.0 + 2.0 * 0.9)
    assert samples[0].advantage == pytest.approx(1.0 + 2.0 * 0.9 - 0.5)


def test_gae_intermediate_lambda_hand_computed():
    # Caso a 2 step calcolato a mano:
    # delta1 = r1 + gamma*0 - v1 = 2.0 - 1.0 = 1.0
    # delta0 = r0 + gamma*v1 - v0 = 1.0 + 0.9*1.0 - 0.5 = 1.4
    # adv1 = delta1 = 1.0
    # adv0 = delta0 + gamma*lambda*adv1 = 1.4 + 0.9*0.5*1.0 = 1.85
    step0 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=0.5, reward=1.0)
    step1 = Step(player=0, state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                 action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                 value=1.0, reward=2.0)
    traj = Trajectory(player=0, steps=[step0, step1])

    samples = to_training_samples([traj], gamma=0.9, gae_lambda=0.5)

    assert samples[1].advantage == pytest.approx(1.0)
    assert samples[1].return_ == pytest.approx(1.0 + 1.0)   # adv + value
    assert samples[0].advantage == pytest.approx(1.85)
    assert samples[0].return_ == pytest.approx(1.85 + 0.5)


def test_normalize_advantages_zero_mean_unit_std():
    samples = [
        TrainingSample(state_feat=np.zeros(1), action_feats=np.zeros((1, 1)),
                       action_index=0, old_log_prob=0.0, full_state_feat=np.zeros(1),
                       return_=0.0, advantage=a)
        for a in [1.0, 2.0, 3.0, 4.0]
    ]
    normalize_advantages(samples)
    advantages = np.array([s.advantage for s in samples])

    assert advantages.mean() == pytest.approx(0.0, abs=1e-5)
    assert advantages.std() == pytest.approx(1.0, abs=1e-5)
