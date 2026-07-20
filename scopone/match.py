"""Partita a piu' mani, con punteggio cumulativo e rotazione del mazziere.

Una singola mano (`GameState`, gestita da `engine.py`) resta l'unita' di
gioco/episodio di base. `MatchState` orchestra piu' mani in sequenza:
- il mazziere ruota di un giocatore ad ogni mano;
- chi inizia a giocare e' il giocatore alla destra del mazziere
  (`(dealer + 1) % 4`), come da convenzione classica;
- il punteggio di ciascuna mano si somma a quello cumulativo per squadra;
- la partita finisce quando, a fine mano, una squadra ha raggiunto o
  superato il punteggio soglia E le due squadre non sono in parita'
  (in caso di parita' oltre soglia si gioca un'altra mano di spareggio,
  come da regola tradizionale).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace

from .engine import is_terminal, step
from .rules import Action
from .scoring import ScoreBreakdown, score_hand
from .state import GameState, new_deal

__all__ = [
    "MatchState",
    "new_match",
    "step_hand",
    "current_hand",
    "is_match_finished",
    "match_result",
]

DEFAULT_TARGET_SCORE = 11


@dataclass(frozen=True)
class MatchState:
    seed: int | None
    target_score: int
    scores: tuple[int, int]              # punteggio cumulativo per squadra
    dealer: int                          # 0..3, mazziere della mano corrente/piu' recente
    hand_number: int                     # numero di mani gia' iniziate (1-indexed)
    hand: GameState | None               # mano in corso; None se la partita e' finita
    finished: bool
    winner: int | None                   # squadra vincitrice (0/1), None se non finita
    history: tuple[ScoreBreakdown, ...]  # punteggio di ciascuna mano completata

    def replace(self, **kwargs) -> "MatchState":
        return replace(self, **kwargs)


def _hand_seed(match_seed: int | None, hand_number: int) -> int | None:
    """Deriva un seed per la mano n-esima in modo deterministico dal seed
    della partita, senza tenere in `MatchState` un oggetto Random mutabile."""
    if match_seed is None:
        return None
    digest = hashlib.sha256(f"{match_seed}:{hand_number}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _deal_hand(match: MatchState) -> MatchState:
    hand_number = match.hand_number + 1
    starting_player = (match.dealer + 1) % 4
    hand = new_deal(seed=_hand_seed(match.seed, hand_number)).replace(current_player=starting_player)
    return match.replace(hand=hand, hand_number=hand_number)


def new_match(
    seed: int | None = None,
    target_score: int = DEFAULT_TARGET_SCORE,
    starting_dealer: int = 0,
) -> MatchState:
    match = MatchState(
        seed=seed,
        target_score=target_score,
        scores=(0, 0),
        dealer=starting_dealer,
        hand_number=0,
        hand=None,
        finished=False,
        winner=None,
        history=(),
    )
    return _deal_hand(match)


def current_hand(match: MatchState) -> GameState | None:
    return match.hand


def is_match_finished(match: MatchState) -> bool:
    return match.finished


def match_result(match: MatchState) -> tuple[tuple[int, int], int | None]:
    """Ritorna (punteggio_cumulativo, squadra_vincitrice). La squadra vincitrice
    e' None se la partita non e' ancora finita."""
    return match.scores, match.winner


def step_hand(match: MatchState, action: Action) -> tuple[MatchState, dict]:
    """Applica un'azione alla mano corrente della partita.

    Se la mano si conclude, aggiorna il punteggio cumulativo, verifica se la
    partita e' terminata e, in caso contrario, ridistribuisce automaticamente
    la mano successiva ruotando il mazziere. `info` contiene sempre
    "is_scopa"; se la mano si e' appena conclusa, contiene anche
    "hand_breakdown" (ScoreBreakdown) e "match_finished" (bool).
    """
    if match.finished or match.hand is None:
        raise ValueError("la partita e' gia' terminata")

    new_hand_state, info = step(match.hand, action)

    if not is_terminal(new_hand_state):
        return match.replace(hand=new_hand_state), info

    breakdown = score_hand(new_hand_state)
    new_scores = (
        match.scores[0] + breakdown.points[0],
        match.scores[1] + breakdown.points[1],
    )
    new_history = match.history + (breakdown,)
    info = dict(info, hand_breakdown=breakdown)

    if new_scores[0] != new_scores[1] and max(new_scores) >= match.target_score:
        winner = 0 if new_scores[0] > new_scores[1] else 1
        finished_match = match.replace(
            scores=new_scores, hand=None, finished=True, winner=winner, history=new_history,
        )
        info["match_finished"] = True
        return finished_match, info

    next_match = match.replace(
        scores=new_scores, dealer=(match.dealer + 1) % 4, history=new_history,
    )
    next_match = _deal_hand(next_match)
    info["match_finished"] = False
    return next_match, info
