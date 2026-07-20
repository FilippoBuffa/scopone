import random

from scopone.engine import is_terminal, legal_actions, new_deal
from scopone.engine import step as engine_step
from scopone.rl.evaluate import play_match, random_agent
from scopone.rl.ismcts import ismcts_agent


def test_ismcts_returns_legal_actions_and_plays_full_hand():
    agent = ismcts_agent(iterations=30, rng=random.Random(5))
    state = new_deal(seed=8)
    while not is_terminal(state):
        action = agent(state, state.current_player)
        assert action in legal_actions(state)
        state, _info = engine_step(state, action)
    assert state.cards_left == 0


def test_ismcts_beats_random_clearly():
    # Anche con un budget minuscolo (100 iterazioni) l'ISMCTS deve dominare
    # il random: su 8 mani duplicate, chiedere almeno il pareggio nei
    # confronti vinti e' molto conservativo (tipicamente vince quasi tutte).
    agent = ismcts_agent(iterations=100, rng=random.Random(1))
    result = play_match(agent, random_agent(random.Random(2)), num_hands=8, seed=3)
    assert result.wins >= result.losses
