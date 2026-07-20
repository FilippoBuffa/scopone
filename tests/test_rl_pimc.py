import random

from scopone.cards import FULL_DECK_MASK, count
from scopone.engine import is_terminal, legal_actions, new_deal, observation
from scopone.engine import step as engine_step
from scopone.rl.evaluate import heuristic_agent
from scopone.rl.network import ActorCriticNet
from scopone.rl.pimc import pimc_agent, sample_world

_TINY_ARCH = dict(hidden_dim=16, num_torso_layers=2, action_embed_dim=8, scorer_hidden_dim=8)


def _midgame_state(seed: int, moves: int = 14):
    """Uno stato a meta' mano raggiunto con mosse dell'euristico (cosi' lo
    storico contiene catture, banche e scope realistiche)."""
    state = new_deal(seed=seed)
    agent = heuristic_agent()
    for _ in range(moves):
        state, _info = engine_step(state, agent(state, state.current_player))
    return state


def test_sample_world_is_consistent_with_public_information():
    rng = random.Random(0)
    for seed in range(5):
        state = _midgame_state(seed)
        player = state.current_player
        obs = observation(state, player)

        for _ in range(10):
            world = sample_world(obs, rng)

            # informazione certa preservata esattamente
            assert world.hands[player] == state.hands[player]
            assert world.table == state.table
            assert world.captured == state.captured
            assert world.scope == state.scope
            assert world.current_player == player
            assert world.cards_left == state.cards_left
            assert world.history == state.history
            assert world.last_capturer_team == state.last_capturer_team

            # le mani nascoste hanno le dimensioni REALI (dedotte dallo storico)
            for seat in range(4):
                assert count(world.hands[seat]) == count(state.hands[seat])

            # nessuna carta duplicata ne' mancante: la partizione copre il mazzo
            union = world.table | world.captured[0] | world.captured[1]
            for seat in range(4):
                assert world.hands[seat] & union == 0
                union |= world.hands[seat]
            assert union == FULL_DECK_MASK

            # nessuna carta gia' vista finisce nelle mani nascoste
            seen = state.hands[player] | state.table | state.captured[0] | state.captured[1]
            for seat in range(4):
                if seat != player:
                    assert world.hands[seat] & seen == 0


def test_sample_world_varies_hidden_hands():
    rng = random.Random(1)
    state = _midgame_state(3)
    obs = observation(state, state.current_player)
    worlds = {tuple(sample_world(obs, rng).hands) for _ in range(20)}
    assert len(worlds) > 1  # la determinizzazione deve campionare, non copiare


def test_pimc_agent_returns_legal_actions_both_modes():
    net = ActorCriticNet(**_TINY_ARCH)
    for mode in ("rollout", "value"):
        agent = pimc_agent(net, num_worlds=3, mode=mode, rng=random.Random(7))
        state = _midgame_state(11)
        action = agent(state, state.current_player)
        assert action in legal_actions(state)


def test_pimc_agent_with_world_inference_returns_legal_actions():
    # Penalita' declined-scopa + verosimiglianza dello storico attive:
    # il percorso di ponderazione dei mondi deve reggere a meta' mano
    # (storico ricco) e restituire azioni legali.
    net = ActorCriticNet(**_TINY_ARCH)
    agent = pimc_agent(
        net, num_worlds=3, mode="value", rng=random.Random(13),
        declined_penalty=1.2, likelihood_weighting=True,
    )
    state = _midgame_state(17)
    action = agent(state, state.current_player)
    assert action in legal_actions(state)


def test_pimc_scores_shapes():
    from scopone.rl.pimc import pimc_scores

    net = ActorCriticNet(**_TINY_ARCH)
    state = _midgame_state(19)
    actions, scores = pimc_scores(
        net, state, state.current_player, num_worlds=2, mode="value",
        rng=random.Random(3),
    )
    assert len(actions) == len(scores)
    assert len(actions) == len(legal_actions(state))


def test_pimc_agent_plays_full_hand():
    net = ActorCriticNet(**_TINY_ARCH)
    agent = pimc_agent(net, num_worlds=2, mode="value", rng=random.Random(9))
    state = new_deal(seed=42)
    while not is_terminal(state):
        action = agent(state, state.current_player)
        assert action in legal_actions(state)
        state, _info = engine_step(state, action)
    assert state.cards_left == 0
