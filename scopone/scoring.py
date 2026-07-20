"""Calcolo del punteggio di fine mano per lo Scopone Scientifico.

Le categorie di punto sono:
- Carte: piu' carte catturate in totale (parita' = nessun punto).
- Denari: piu' carte di denari catturate (parita' = nessun punto).
- Settebello: chi ha catturato il 7 di denari (sempre assegnato a qualcuno).
- Primiera: somma, per ciascun seme, del valore primiera piu' alto posseduto
  in quel seme (parita' = nessun punto).
- Scope: ogni scopa fatta durante la mano vale 1 punto.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cards import (
    DENARI,
    PRIMIERA_VALUE,
    SETTEBELLO,
    cards_of_suit_mask,
    count,
    has_card,
    iter_cards,
    rank_of,
)
from .state import GameState

_DENARI_MASK = cards_of_suit_mask(DENARI)


def _winner(a: int, b: int) -> int | None:
    if a > b:
        return 0
    if b > a:
        return 1
    return None


def primiera_value(captured_mask: int) -> int:
    """Somma, sui 4 semi, il valore primiera della carta piu' alta posseduta
    in quel seme (0 se la squadra non ha nessuna carta di quel seme)."""
    total = 0
    for suit in range(4):
        suit_mask = captured_mask & cards_of_suit_mask(suit)
        best = 0
        for card in iter_cards(suit_mask):
            best = max(best, PRIMIERA_VALUE[rank_of(card)])
        total += best
    return total


@dataclass(frozen=True)
class ScoreBreakdown:
    points: tuple[int, int]
    carte_count: tuple[int, int]
    denari_count: tuple[int, int]
    primiera_value: tuple[int, int]
    scope: tuple[int, int]
    carte_winner: int | None
    denari_winner: int | None
    settebello_winner: int | None
    primiera_winner: int | None


def score_hand(state: GameState) -> ScoreBreakdown:
    captured = state.captured

    carte_count = (count(captured[0]), count(captured[1]))
    denari_count = (count(captured[0] & _DENARI_MASK), count(captured[1] & _DENARI_MASK))
    primiera = (primiera_value(captured[0]), primiera_value(captured[1]))

    if has_card(captured[0], SETTEBELLO):
        settebello_winner = 0
    elif has_card(captured[1], SETTEBELLO):
        settebello_winner = 1
    else:
        settebello_winner = None

    carte_winner = _winner(*carte_count)
    denari_winner = _winner(*denari_count)
    primiera_winner = _winner(*primiera)

    points = [0, 0]
    for winner in (carte_winner, denari_winner, primiera_winner, settebello_winner):
        if winner is not None:
            points[winner] += 1
    points[0] += state.scope[0]
    points[1] += state.scope[1]

    return ScoreBreakdown(
        points=(points[0], points[1]),
        carte_count=carte_count,
        denari_count=denari_count,
        primiera_value=primiera,
        scope=state.scope,
        carte_winner=carte_winner,
        denari_winner=denari_winner,
        settebello_winner=settebello_winner,
        primiera_winner=primiera_winner,
    )
