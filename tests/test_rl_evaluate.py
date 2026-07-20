from scopone.engine import legal_actions
from scopone.rl.evaluate import heuristic_agent, play_match


def _first_legal_agent():
    def agent(state, player):
        return legal_actions(state)[0]

    return agent


def test_play_match_alternating_seats_is_order_symmetric():
    # Con l'alternanza dei sedili, scambiare l'ordine degli argomenti (stesso
    # seed -> stesse smazzate) produce ESATTAMENTE il risultato speculare:
    # l'insieme delle coppie (smazzata, disposizione ai sedili) giocate e'
    # identico nei due match, cambia solo da quale punto di vista si conta.
    # E' la proprieta' che elimina il bias strutturale di posizione (squadra
    # 0 apre su tavolo vuoto, squadra 1 chiude la mano).
    first = heuristic_agent()
    second = _first_legal_agent()

    r1 = play_match(first, second, num_hands=6, seed=123)
    r2 = play_match(second, first, num_hands=6, seed=123)

    assert r1.wins == r2.losses
    assert r1.losses == r2.wins
    assert r1.ties == r2.ties
    assert r1.avg_score_diff == -r2.avg_score_diff
