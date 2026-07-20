"""Stato di gioco immutabile per una mano di Scopone Scientifico."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from .cards import FULL_DECK_MASK, NUM_CARDS, add_card, bit

NUM_PLAYERS = 4
CARDS_PER_PLAYER = NUM_CARDS // NUM_PLAYERS  # 10


def team_of(player: int) -> int:
    """Squadre fisse: giocatori 0,2 = squadra 0; giocatori 1,3 = squadra 1."""
    return player % 2


@dataclass(frozen=True)
class GameState:
    hands: tuple[int, int, int, int]
    table: int
    captured: tuple[int, int]          # bitmask cumulativo carte prese, per squadra (0,1)
    last_capturer_team: int | None     # squadra che ha fatto l'ultima presa (None se nessuna ancora)
    scope: tuple[int, int]             # conteggio scope per squadra (0,1)
    current_player: int                # 0..3
    cards_left: int                    # carte totali ancora in mano a tutti i giocatori
    # storico pubblico delle giocate di questa mano: (giocatore, carta, cattura),
    # in ordine cronologico. Informazione che qualunque giocatore vede dal vivo
    # al tavolo (chi ha giocato cosa), non solo gli aggregati per squadra.
    history: tuple[tuple[int, int, int], ...] = ()
    # per ciascun giocatore (0..3), bitmask a 10 bit (bit r-1 = rank r) dei
    # rank per cui ha rifiutato un'occasione di scopa disponibile in questa
    # mano (ha giocato una carta diversa pur potendo, con un'altra carta di
    # quel rank, svuotare il tavolo). Informazione pubblica deducibile da
    # chiunque osservi il tavolo: un forte indizio (non una certezza, dato
    # che rifiutare e' comunque permesso) che quel giocatore non abbia carte
    # di quel rank.
    declined_scopa: tuple[int, int, int, int] = (0, 0, 0, 0)

    def replace(self, **kwargs) -> "GameState":
        return replace(self, **kwargs)


def new_deal(seed: int | None = None) -> GameState:
    """Mischia le 40 carte e distribuisce 10 carte a ciascuno dei 4 giocatori.

    Nessuna carta scoperta in tavola all'inizio (Scopone Scientifico classico).
    """
    rng = random.Random(seed)
    deck = list(range(NUM_CARDS))
    rng.shuffle(deck)

    hands = [0, 0, 0, 0]
    for player in range(NUM_PLAYERS):
        for i in range(CARDS_PER_PLAYER):
            card = deck[player * CARDS_PER_PLAYER + i]
            hands[player] = add_card(hands[player], card)

    return GameState(
        hands=tuple(hands),
        table=0,
        captured=(0, 0),
        last_capturer_team=None,
        scope=(0, 0),
        current_player=0,
        cards_left=NUM_CARDS,
    )
