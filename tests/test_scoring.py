from scopone.cards import card_id, bit, SETTEBELLO
from scopone.state import GameState
from scopone.scoring import score_hand, primiera_value


def make_state(captured, scope=(0, 0)):
    return GameState(
        hands=(0, 0, 0, 0),
        table=0,
        captured=captured,
        last_capturer_team=None,
        scope=scope,
        current_player=0,
        cards_left=0,
    )


def mask(*cards):
    m = 0
    for c in cards:
        m |= bit(c)
    return m


def test_carte_winner_more_cards():
    team0 = mask(*[card_id(0, r) for r in range(1, 8)])  # 7 carte
    team1 = mask(*[card_id(1, r) for r in range(1, 6)])   # 5 carte
    state = make_state((team0, team1))
    result = score_hand(state)
    assert result.carte_winner == 0
    assert result.points[0] >= 1


def test_carte_tie_gives_no_point():
    team0 = mask(card_id(0, 1), card_id(0, 2))
    team1 = mask(card_id(1, 1), card_id(1, 2))
    state = make_state((team0, team1))
    result = score_hand(state)
    assert result.carte_winner is None


def test_denari_winner():
    team0 = mask(card_id(0, 1), card_id(0, 2), card_id(0, 3))  # 3 denari
    team1 = mask(card_id(1, 1), card_id(2, 1))                  # 0 denari
    state = make_state((team0, team1))
    result = score_hand(state)
    assert result.denari_winner == 0
    assert result.denari_count == (3, 0)


def test_settebello_winner():
    team0 = mask(SETTEBELLO)
    team1 = mask(card_id(1, 7))
    state = make_state((team0, team1))
    result = score_hand(state)
    assert result.settebello_winner == 0


def test_primiera_value_takes_best_card_per_suit():
    # Denari: 7 (21) e asso (16) -> vince il 7. Coppe: solo un 4 (14).
    captured = mask(card_id(0, 7), card_id(0, 1), card_id(1, 4))
    assert primiera_value(captured) == 21 + 14


def test_primiera_missing_suit_contributes_zero():
    # Solo denari: 7 -> 21. Gli altri 3 semi assenti contribuiscono 0.
    captured = mask(card_id(0, 7))
    assert primiera_value(captured) == 21


def test_primiera_winner_uses_best_combination():
    team0 = mask(card_id(0, 7), card_id(1, 6))   # 21 + 18 = 39
    team1 = mask(card_id(2, 5), card_id(3, 5))   # 15 + 15 = 30
    state = make_state((team0, team1))
    result = score_hand(state)
    assert result.primiera_winner == 0
    assert result.primiera_value == (39, 30)


def test_scope_points_are_added_directly():
    state = make_state((mask(card_id(0, 1)), mask(card_id(1, 1))), scope=(2, 1))
    result = score_hand(state)
    assert result.points[0] >= 2
    assert result.points[1] >= 1


def test_full_breakdown_sums_correctly():
    # Squadra 0: vince carte, denari, settebello, primiera; +1 scopa.
    team0 = mask(
        SETTEBELLO,               # denari + settebello
        card_id(0, 6),            # denari (primiera alta)
        card_id(1, 6), card_id(2, 6), card_id(3, 6),  # una carta forte per ogni altro seme
    )
    team1 = mask(card_id(0, 2))  # una sola carta, seme denari ma valore basso
    state = make_state((team0, team1), scope=(1, 0))

    result = score_hand(state)
    assert result.carte_winner == 0
    assert result.denari_winner == 0
    assert result.settebello_winner == 0
    assert result.primiera_winner == 0
    # 4 punti "di squadra" (carte, denari, settebello, primiera) + 1 scopa = 5
    assert result.points == (5, 0)
