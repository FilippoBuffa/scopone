import numpy as np
import pytest

from scopone.cards import NUM_CARDS, NUM_RANKS, bit, card_id
from scopone.engine import Observation
from scopone.rl.features import (
    ACTION_DIM,
    FULL_STATE_DIM,
    OBSERVATION_DIM,
    encode_action,
    encode_full_state,
    encode_observation,
    mask_to_vector,
)
from scopone.rules import Action
from scopone.state import GameState


def test_mask_to_vector_shape_and_bits():
    mask = bit(card_id(0, 1)) | bit(card_id(2, 5))
    vec = mask_to_vector(mask)
    assert vec.shape == (NUM_CARDS,)
    assert vec[card_id(0, 1)] == 1.0
    assert vec[card_id(2, 5)] == 1.0
    assert vec.sum() == 2.0


def test_encode_observation_shape_and_values():
    obs = Observation(
        player=0,
        own_hand=bit(card_id(0, 1)),
        table=bit(card_id(1, 2)),
        captured_own_team=bit(card_id(2, 3)),
        captured_opponent_team=bit(card_id(3, 4)),
        scope_own_team=1,
        scope_opponent_team=2,
        current_player=0,
        cards_left=36,
    )
    vec = encode_observation(obs)
    assert vec.shape == (OBSERVATION_DIM,)
    assert set(np.unique(vec[: NUM_CARDS * 4])) <= {0.0, 1.0}
    # scope_own, scope_opponent, cards_left normalizzati
    assert vec[-3] == pytest.approx(1 / 5)
    assert vec[-2] == pytest.approx(2 / 5)
    assert vec[-1] == pytest.approx(36 / NUM_CARDS)


def test_encode_full_state_reorders_hands_relative_to_player():
    own = bit(card_id(0, 1))
    next_opp = bit(card_id(0, 2))
    partner = bit(card_id(0, 3))
    prev_opp = bit(card_id(0, 4))
    state = GameState(
        hands=(own, next_opp, partner, prev_opp),
        table=0,
        captured=(0, 0),
        last_capturer_team=None,
        scope=(0, 0),
        current_player=0,
        cards_left=36,
    )
    vec = encode_full_state(state, player=0)
    assert vec.shape == (FULL_STATE_DIM,)

    n = NUM_CARDS
    own_block = vec[0:n]
    next_block = vec[n:2 * n]
    partner_block = vec[2 * n:3 * n]
    prev_block = vec[3 * n:4 * n]

    assert own_block[card_id(0, 1)] == 1.0
    assert next_block[card_id(0, 2)] == 1.0
    assert partner_block[card_id(0, 3)] == 1.0
    assert prev_block[card_id(0, 4)] == 1.0


def test_encode_full_state_seat_rotation_for_non_zero_player():
    # Per il giocatore 2, il partner e' il giocatore 0, il prossimo e' il 3,
    # il precedente e' il 1.
    hands = (bit(card_id(0, 1)), bit(card_id(0, 2)), bit(card_id(0, 3)), bit(card_id(0, 4)))
    state = GameState(
        hands=hands, table=0, captured=(0, 0), last_capturer_team=None,
        scope=(0, 0), current_player=2, cards_left=36,
    )
    vec = encode_full_state(state, player=2)
    n = NUM_CARDS
    own_block = vec[0:n]        # giocatore 2
    next_block = vec[n:2 * n]   # giocatore 3
    partner_block = vec[2 * n:3 * n]  # giocatore 0
    prev_block = vec[3 * n:4 * n]     # giocatore 1

    assert own_block[card_id(0, 3)] == 1.0
    assert next_block[card_id(0, 4)] == 1.0
    assert partner_block[card_id(0, 1)] == 1.0
    assert prev_block[card_id(0, 2)] == 1.0


def test_encode_observation_includes_played_by_seat_history():
    history = (
        (0, card_id(0, 1), 0),  # se stesso ha giocato Asso di denari
        (1, card_id(0, 2), 0),  # prossimo avversario ha giocato 2 di denari
        (2, card_id(0, 3), 0),  # compagno ha giocato 3 di denari
        (3, card_id(0, 4), 0),  # avversario precedente ha giocato 4 di denari
    )
    obs = Observation(
        player=0, own_hand=0, table=0, captured_own_team=0, captured_opponent_team=0,
        scope_own_team=0, scope_opponent_team=0, current_player=0, cards_left=36,
        history=history,
    )
    vec = encode_observation(obs)
    n = NUM_CARDS
    own_played, next_played, partner_played, prev_played = (
        vec[4 * n:5 * n], vec[5 * n:6 * n], vec[6 * n:7 * n], vec[7 * n:8 * n],
    )

    assert own_played[card_id(0, 1)] == 1.0
    assert next_played[card_id(0, 2)] == 1.0
    assert partner_played[card_id(0, 3)] == 1.0
    assert prev_played[card_id(0, 4)] == 1.0
    assert own_played.sum() == 1.0  # solo la carta effettivamente giocata da quel posto


def test_encode_full_state_includes_played_by_seat_history_relative_to_player():
    history = (
        (2, card_id(0, 1), 0),  # se stesso (giocatore 2) ha giocato Asso di denari
        (3, card_id(0, 2), 0),  # prossimo avversario (giocatore 3)
        (0, card_id(0, 3), 0),  # compagno (giocatore 0)
        (1, card_id(0, 4), 0),  # avversario precedente (giocatore 1)
    )
    state = GameState(
        hands=(0, 0, 0, 0), table=0, captured=(0, 0), last_capturer_team=None,
        scope=(0, 0), current_player=2, cards_left=36, history=history,
    )
    vec = encode_full_state(state, player=2)
    n = NUM_CARDS
    # dopo i 4 blocchi di mani (own,next,partner,prev) e table/captured_own/captured_opp
    # arrivano i 4 piani di storico, sempre nell'ordine (own,next,partner,prev)
    offset = 7 * n
    own_played, next_played, partner_played, prev_played = (
        vec[offset:offset + n], vec[offset + n:offset + 2 * n],
        vec[offset + 2 * n:offset + 3 * n], vec[offset + 3 * n:offset + 4 * n],
    )

    assert own_played[card_id(0, 1)] == 1.0
    assert next_played[card_id(0, 2)] == 1.0
    assert partner_played[card_id(0, 3)] == 1.0
    assert prev_played[card_id(0, 4)] == 1.0


def test_encode_observation_includes_declined_scopa_relative_to_player():
    # giocatore 0 (se stesso) ha rifiutato una scopa per rank 7 (bit 6);
    # il compagno (giocatore 2) ha rifiutato per rank 3 (bit 2).
    declined_scopa = (1 << 6, 0, 1 << 2, 0)
    obs = Observation(
        player=0, own_hand=0, table=0, captured_own_team=0, captured_opponent_team=0,
        scope_own_team=0, scope_opponent_team=0, current_player=0, cards_left=36,
        declined_scopa=declined_scopa,
    )
    vec = encode_observation(obs)

    n = NUM_CARDS
    offset = 8 * n  # dopo le 4 maschere carte + i 4 piani storico giocate
    own_declined = vec[offset:offset + NUM_RANKS]
    partner_declined = vec[offset + 2 * NUM_RANKS:offset + 3 * NUM_RANKS]

    assert own_declined[6] == 1.0  # rank 7 -> indice 6
    assert own_declined.sum() == 1.0
    assert partner_declined[2] == 1.0  # rank 3 -> indice 2


def test_encode_full_state_includes_declined_scopa_relative_to_player():
    # per il giocatore 2, il prossimo avversario e' il giocatore 3.
    declined_scopa = (0, 0, 0, 1 << 9)  # giocatore 3 ha rifiutato per rank 10
    state = GameState(
        hands=(0, 0, 0, 0), table=0, captured=(0, 0), last_capturer_team=None,
        scope=(0, 0), current_player=2, cards_left=36, declined_scopa=declined_scopa,
    )
    vec = encode_full_state(state, player=2)

    n = NUM_CARDS
    offset = 11 * n  # dopo le 4 mani + table/captured_own/captured_opp + 4 piani storico
    next_declined = vec[offset + NUM_RANKS:offset + 2 * NUM_RANKS]

    assert next_declined[9] == 1.0  # rank 10 -> indice 9


def test_encode_action_shape_and_bits():
    played = card_id(1, 5)
    captured = bit(card_id(0, 2)) | bit(card_id(3, 3))
    action = Action(card=played, capture=captured)
    table = captured  # cattura tutto il tavolo (2+3=5): scopa, tavolo risultante vuoto
    unseen = np.zeros(NUM_RANKS, dtype=np.float32)
    unseen[4] = 0.75  # rank 5 (indice 4) -> penultimo scalare (rank giocato)

    vec = encode_action(action, unseen, table)
    assert vec.shape == (ACTION_DIM,)
    assert vec[played] == 1.0
    assert vec[NUM_CARDS + card_id(0, 2)] == 1.0
    assert vec[NUM_CARDS + card_id(3, 3)] == 1.0
    assert vec[-2] == 0.75
    assert vec[-1] == 0.0  # tavolo risultante vuoto: nessuna scopa possibile
    assert vec.sum() == 3.75


def test_encode_action_scopa_danger_on_empty_table_discard():
    # Banca su tavolo vuoto: il tavolo risultante e' la sola carta scartata,
    # catturabile (con scopa) da ogni copia nascosta del suo stesso rank.
    played = card_id(2, 8)  # Fante di bastoni
    action = Action(card=played, capture=0)
    unseen = np.zeros(NUM_RANKS, dtype=np.float32)
    unseen[7] = 0.75  # rank 8: 3 copie fuori

    vec = encode_action(action, unseen, table=0)
    assert vec[-2] == 0.75
    assert vec[-1] == 0.75


def test_encode_action_scopa_danger_on_low_sum_table():
    # Banca di un 4 su un tavolo con un 3: tavolo risultante {3, 4}, somma 7:
    # ogni 7 nascosto puo' catturare tutto (scopa). Il pericolo dipende dal
    # rank-somma (7), non dal rank giocato (4).
    played = card_id(0, 4)
    action = Action(card=played, capture=0)
    table = bit(card_id(1, 3))
    unseen = np.zeros(NUM_RANKS, dtype=np.float32)
    unseen[6] = 0.5   # rank 7: 2 copie fuori
    unseen[3] = 0.25  # rank 4: 1 copia fuori

    vec = encode_action(action, unseen, table)
    assert vec[-2] == 0.25  # copie fuori del rank giocato (4)
    assert vec[-1] == 0.5   # copie fuori del rank-somma del tavolo (7)


def test_encode_action_scopa_danger_zero_when_sum_exceeds_ten():
    # Tavolo risultante {Re, 4}: somma 14 > 10, nessuna carta singola puo'
    # catturare tutto -> pericolo scopa 0.
    played = card_id(0, 4)
    action = Action(card=played, capture=0)
    table = bit(card_id(1, 10))
    unseen = np.full(NUM_RANKS, 1.0, dtype=np.float32)

    vec = encode_action(action, unseen, table)
    assert vec[-1] == 0.0
