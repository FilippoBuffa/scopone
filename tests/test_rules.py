from scopone.cards import card_id, bit
from scopone.state import GameState
from scopone.rules import Action, legal_actions, apply_action


def make_state(hands, table, current_player=0, cards_left=None, captured=(0, 0),
                scope=(0, 0), last_capturer_team=None):
    if cards_left is None:
        cards_left = sum(bin(h).count("1") for h in hands)
    return GameState(
        hands=tuple(hands),
        table=table,
        captured=captured,
        last_capturer_team=last_capturer_team,
        scope=scope,
        current_player=current_player,
        cards_left=cards_left,
    )


def test_direct_match_forces_single_capture_over_sum_combo():
    # Tavolo: 1,2,3 di denari. Giocando un 3, il match diretto col 3 e'
    # obbligatorio: non deve comparire la combinazione 1+2.
    c1, c2, c3 = card_id(0, 1), card_id(0, 2), card_id(0, 3)
    table = bit(c1) | bit(c2) | bit(c3)
    played = card_id(1, 3)  # 3 di coppe
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    actions = legal_actions(state)
    assert len(actions) == 1
    assert actions[0] == Action(card=played, capture=bit(c3))


def test_direct_match_captures_all_cards_of_same_rank():
    # Due 4 in tavola (semi diversi): giocando un 4, si catturano entrambi.
    c1, c2 = card_id(0, 4), card_id(1, 4)
    table = bit(c1) | bit(c2)
    played = card_id(2, 4)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    actions = legal_actions(state)
    assert len(actions) == 1
    assert actions[0].capture == (bit(c1) | bit(c2))


def test_sum_combo_capture_when_no_direct_match():
    # Tavolo: 2 e 4 (nessun 6 diretto). Giocando un 6, si cattura {2,4}.
    c2, c4 = card_id(0, 2), card_id(0, 4)
    table = bit(c2) | bit(c4)
    played = card_id(1, 6)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    actions = legal_actions(state)
    assert len(actions) == 1
    assert actions[0].capture == (bit(c2) | bit(c4))


def test_multiple_sum_combos_are_all_legal_choices():
    # Tavolo: 1,4,2,3 (nessun 5 diretto). Giocando un 5: {1,4} e {2,3}.
    c1, c4, c2, c3 = card_id(0, 1), card_id(0, 4), card_id(1, 2), card_id(1, 3)
    table = bit(c1) | bit(c4) | bit(c2) | bit(c3)
    played = card_id(2, 5)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    actions = legal_actions(state)
    captures = {a.capture for a in actions}
    assert captures == {bit(c1) | bit(c4), bit(c2) | bit(c3)}


def test_banca_when_no_capture_possible():
    # Tavolo: solo un 9. Giocando un 2, nessuna cattura possibile.
    c9 = card_id(0, 9)
    table = bit(c9)
    played = card_id(1, 2)
    state = make_state(hands=[bit(played), 0, 0, 0], table=table)

    actions = legal_actions(state)
    assert actions == [Action(card=played, capture=0)]

    new_state, is_scopa = apply_action(state, actions[0])
    assert not is_scopa
    assert new_state.table == (bit(c9) | bit(played))
    assert new_state.hands[0] == 0


def test_scopa_detected_when_table_cleared_and_not_last_play():
    c3 = card_id(0, 3)
    played = card_id(1, 3)
    other_card = card_id(3, 7)
    # Il giocatore 0 ha ancora un'altra carta in mano dopo questa giocata,
    # quindi cards_left > 0 dopo la giocata: non e' l'ultima carta della mano.
    state = make_state(
        hands=[bit(played) | bit(other_card), bit(card_id(2, 1)), 0, 0],
        table=bit(c3),
    )

    action = Action(card=played, capture=bit(c3))
    new_state, is_scopa = apply_action(state, action)

    assert is_scopa
    assert new_state.scope[0] == 1
    assert new_state.table == 0
    assert new_state.captured[0] == (bit(c3) | bit(played))
    assert new_state.last_capturer_team == 0


def test_no_scopa_on_last_play_of_the_hand():
    c3 = card_id(0, 3)
    played = card_id(1, 3)
    # Un solo giocatore con una sola carta in mano: questa e' l'ultima
    # giocata dell'intera mano (cards_left arriva a 0).
    state = make_state(hands=[bit(played), 0, 0, 0], table=bit(c3))

    action = Action(card=played, capture=bit(c3))
    new_state, is_scopa = apply_action(state, action)

    assert not is_scopa
    assert new_state.scope[0] == 0
    assert new_state.captured[0] == (bit(c3) | bit(played))
    assert new_state.cards_left == 0


def test_leftover_table_cards_go_to_last_capturer_at_end_of_hand():
    banked = card_id(3, 9)  # carta che rimarra' scoperta in tavola
    c3 = card_id(0, 3)
    played = card_id(1, 3)
    state = make_state(
        hands=[bit(played), 0, 0, 0],
        table=bit(c3) | bit(banked),
        last_capturer_team=1,  # la squadra 1 ha fatto l'ultima presa in precedenza
    )

    action = Action(card=played, capture=bit(c3))
    new_state, is_scopa = apply_action(state, action)

    # Dopo la cattura di c3, in tavola resta `banked`: il tavolo non si
    # svuota, quindi non e' una scopa.
    assert not is_scopa
    # Ma essendo l'ultima giocata della mano, `banked` viene assegnata
    # alla squadra che ha appena catturato (squadra 0, l'ultima a prendere).
    assert new_state.table == 0
    assert new_state.captured[0] == (bit(c3) | bit(played) | bit(banked))
    assert new_state.captured[1] == 0


def test_declined_scopa_recorded_when_player_could_have_swept_table():
    # Tavolo con un solo 7: giocare qualunque altra carta rifiuta una scopa
    # disponibile per rank 7.
    c7 = card_id(0, 7)
    other = card_id(1, 3)
    state = make_state(hands=[bit(other), 0, 0, 0], table=bit(c7))

    new_state, _ = apply_action(state, Action(card=other, capture=0))

    assert new_state.declined_scopa[0] == (1 << 6)  # bit per rank 7
    assert new_state.declined_scopa[1:] == (0, 0, 0)


def test_declined_scopa_not_recorded_when_player_takes_the_scopa():
    # Se il giocatore gioca proprio la carta che fa scopa, non e' una rifiuto.
    c7 = card_id(0, 7)
    played = card_id(1, 7)
    state = make_state(hands=[bit(played), 0, 0, 0], table=bit(c7), cards_left=2)

    new_state, is_scopa = apply_action(state, Action(card=played, capture=bit(c7)))

    assert is_scopa
    assert new_state.declined_scopa == (0, 0, 0, 0)


def test_declined_scopa_not_recorded_when_no_scopa_was_possible():
    # Tavolo con due carte che non possono essere svuotate da nessun rank
    # singolo: nessuna scopa era disponibile, quindi nessun rifiuto.
    c2 = card_id(0, 2)
    c9 = card_id(1, 9)
    played = card_id(2, 5)
    state = make_state(hands=[bit(played), 0, 0, 0], table=bit(c2) | bit(c9))

    new_state, _ = apply_action(state, Action(card=played, capture=0))

    assert new_state.declined_scopa == (0, 0, 0, 0)
