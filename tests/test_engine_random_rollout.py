import random

from scopone.cards import NUM_CARDS, count
from scopone.engine import is_terminal, legal_actions, new_deal, result, step

NUM_GAMES = 500


def play_random_game(seed: int):
    state = new_deal(seed=seed)
    agent_rng = random.Random(seed * 7919 + 1)

    while not is_terminal(state):
        actions = legal_actions(state)
        assert actions, "il giocatore di turno deve avere sempre almeno una mossa legale"

        action = agent_rng.choice(actions)
        state, info = step(state, action)

        total = (
            sum(count(h) for h in state.hands)
            + count(state.table)
            + count(state.captured[0])
            + count(state.captured[1])
        )
        assert total == NUM_CARDS, "nessuna carta deve apparire o sparire durante la mano"

    return state


def test_random_rollouts_preserve_card_count_and_terminate():
    for seed in range(NUM_GAMES):
        final_state = play_random_game(seed)

        assert is_terminal(final_state)
        assert sum(final_state.hands) == 0

        if final_state.last_capturer_team is not None:
            assert final_state.table == 0, (
                "a fine mano il tavolo deve essere vuoto se qualcuno ha "
                "fatto almeno una presa"
            )

        captured_total = count(final_state.captured[0]) + count(final_state.captured[1])
        assert captured_total + count(final_state.table) == NUM_CARDS


def test_random_rollouts_produce_plausible_scores():
    for seed in range(NUM_GAMES):
        final_state = play_random_game(seed)
        points_a, points_b = result(final_state)

        assert points_a >= 0 and points_b >= 0

        non_scope_points = (points_a + points_b) - sum(final_state.scope)
        # carte, denari, settebello, primiera: al massimo 1 punto ciascuna,
        # assegnate ad una sola squadra (o nessuna in caso di parita').
        assert 0 <= non_scope_points <= 4
