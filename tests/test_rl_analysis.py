from scopone.cards import bit, card_id
from scopone.rl.analysis import critical_moment_spread, estimate_action_values
from scopone.rl.network import ActorCriticNet
from scopone.state import GameState


def make_state(hands, table, current_player=0):
    return GameState(
        hands=tuple(hands), table=table, captured=(0, 0), last_capturer_team=None,
        scope=(0, 0), current_player=current_player,
        cards_left=sum(bin(h).count("1") for h in hands),
    )


def test_estimate_action_values_returns_one_value_per_legal_action():
    net = ActorCriticNet()
    # Tavolo con 1,4,2,3 (nessun 5 diretto): giocando un 5 ci sono due
    # combinazioni di cattura possibili -> piu' di un'azione legale.
    c1, c4, c2, c3 = card_id(0, 1), card_id(0, 4), card_id(1, 2), card_id(1, 3)
    table = bit(c1) | bit(c4) | bit(c2) | bit(c3)
    played = card_id(2, 5)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    values = estimate_action_values(net, state, player=0)
    assert len(values) == 2
    assert all(isinstance(v, float) for v in values.values())


def test_critical_moment_spread_zero_when_single_legal_action():
    net = ActorCriticNet()
    # Tavolo vuoto: l'unica carta in mano puo' solo essere bancata -> 1 sola azione.
    played = card_id(0, 9)
    state = make_state(hands=[bit(played), 0, 0, 0], table=0)

    assert critical_moment_spread(net, state, player=0) == 0.0


def test_critical_moment_spread_is_non_negative():
    net = ActorCriticNet()
    c1, c4, c2, c3 = card_id(0, 1), card_id(0, 4), card_id(1, 2), card_id(1, 3)
    table = bit(c1) | bit(c4) | bit(c2) | bit(c3)
    played = card_id(2, 5)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    assert critical_moment_spread(net, state, player=0) >= 0.0
