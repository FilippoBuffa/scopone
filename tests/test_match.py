import random

from scopone.cards import bit, card_id
from scopone.engine import legal_actions
from scopone.match import MatchState, new_match, step_hand
from scopone.rules import Action, apply_action
from scopone.scoring import score_hand
from scopone.state import GameState

MAX_HANDS_SAFETY_CAP = 200


def _play_one_hand(match: MatchState, rng: random.Random):
    """Gioca in modo casuale finche' la mano corrente non si conclude
    (con o senza fine partita). Ritorna (match_aggiornato, info_ultimo_step)."""
    while True:
        actions = legal_actions(match.hand)
        action = rng.choice(actions)
        match, info = step_hand(match, action)
        if "hand_breakdown" in info:
            return match, info


def test_dealer_rotates_and_starting_player_is_to_the_right():
    # target_score altissimo cosi' la partita non finisce durante il test.
    match = new_match(seed=123, target_score=1000)
    rng = random.Random(123)

    assert match.dealer == 0
    assert match.hand.current_player == 1  # (dealer + 1) % 4

    expected_dealer = 0
    for _ in range(6):
        match, _ = _play_one_hand(match, rng)
        expected_dealer = (expected_dealer + 1) % 4
        assert match.dealer == expected_dealer
        assert match.hand is not None
        assert match.hand.current_player == (expected_dealer + 1) % 4


def test_cumulative_score_matches_sum_of_history():
    match = new_match(seed=7, target_score=11)
    rng = random.Random(7)

    while not match.finished:
        match, _ = _play_one_hand(match, rng)

    total_a = sum(b.points[0] for b in match.history)
    total_b = sum(b.points[1] for b in match.history)
    assert match.scores == (total_a, total_b)


def test_match_finishes_when_unequal_and_above_threshold():
    # Costruiamo una mano ad un solo passo dal terminare, con carte gia'
    # catturate tali che la squadra 0 avra' un vantaggio netto.
    team0_captured = bit(card_id(1, 1)) | bit(card_id(1, 2)) | bit(card_id(1, 3)) | bit(card_id(1, 4)) | bit(card_id(1, 5))
    team1_captured = bit(card_id(2, 1)) | bit(card_id(2, 2)) | bit(card_id(2, 3))
    last_card = card_id(3, 9)

    hand = GameState(
        hands=(bit(last_card), 0, 0, 0),
        table=0,
        captured=(team0_captured, team1_captured),
        last_capturer_team=None,
        scope=(0, 0),
        current_player=0,
        cards_left=1,
    )
    match = MatchState(
        seed=None, target_score=11, scores=(10, 10), dealer=0, hand_number=1,
        hand=hand, finished=False, winner=None, history=(),
    )

    action = Action(card=last_card, capture=0)
    final_hand_state, _ = apply_action(hand, action)
    expected_breakdown = score_hand(final_hand_state)
    expected_scores = (10 + expected_breakdown.points[0], 10 + expected_breakdown.points[1])
    assert expected_scores[0] != expected_scores[1]  # la squadra 0 ha un vantaggio netto per costruzione

    new_match, info = step_hand(match, action)

    assert new_match.scores == expected_scores
    assert new_match.finished
    assert new_match.hand is None
    assert new_match.winner == (0 if expected_scores[0] > expected_scores[1] else 1)
    assert info["match_finished"] is True


def test_match_continues_on_tie_above_threshold():
    # Nessuna cattura pregressa, ma una scopa a testa gia' registrata:
    # la mano finira' in parita' (1, 1), portando il punteggio a (11, 11).
    last_card = card_id(3, 9)
    hand = GameState(
        hands=(bit(last_card), 0, 0, 0),
        table=0,
        captured=(0, 0),
        last_capturer_team=None,
        scope=(1, 1),
        current_player=0,
        cards_left=1,
    )
    match = MatchState(
        seed=None, target_score=11, scores=(10, 10), dealer=2, hand_number=1,
        hand=hand, finished=False, winner=None, history=(),
    )

    action = Action(card=last_card, capture=0)
    new_match, info = step_hand(match, action)

    assert new_match.scores == (11, 11)
    assert not new_match.finished
    assert info["match_finished"] is False
    # la mano successiva deve comunque essere stata distribuita, con
    # mazziere ruotato e nuovo giocatore di partenza.
    assert new_match.dealer == 3
    assert new_match.hand is not None
    assert new_match.hand.current_player == 0  # (dealer 3 + 1) % 4


def test_random_matches_terminate_with_a_strict_winner():
    for seed in range(30):
        match = new_match(seed=seed, target_score=11)
        rng = random.Random(seed * 13 + 1)

        hands_played = 0
        while not match.finished:
            match, _ = _play_one_hand(match, rng)
            hands_played += 1
            assert hands_played < MAX_HANDS_SAFETY_CAP

        assert match.winner in (0, 1)
        assert match.scores[match.winner] > match.scores[1 - match.winner]
        assert match.scores[match.winner] >= 11
