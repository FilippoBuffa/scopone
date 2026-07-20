"""Generazione delle mosse legali e applicazione di una mossa.

Regole di cattura (Scopone Scientifico classico):
- Se in tavola c'e' almeno una carta con lo stesso rank della carta giocata,
  la presa e' obbligatoria e cattura TUTTE le carte di quel rank (non e' possibile
  scegliere una combinazione a somma in alternativa).
- Altrimenti, si possono catturare una o piu' carte la cui somma dei rank e'
  uguale al rank della carta giocata (se esistono piu' combinazioni possibili,
  il giocatore sceglie quale giocare: azioni distinte).
- Se nessuna cattura e' possibile, la carta giocata resta in tavola ("banca").
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .cards import bit, iter_cards, rank_of, remove_card
from .state import GameState, team_of


@dataclass(frozen=True)
class Action:
    card: int      # carta giocata dalla mano del giocatore corrente
    capture: int   # bitmask delle carte di tavolo catturate (0 = nessuna cattura, "banca")


def _capture_options(table: int, rank: int) -> list[int]:
    """Ritorna la lista di bitmask di cattura possibili per una carta di rank `rank`.

    Se esistono match diretti di rank, ritorna un'unica opzione (tutte le carte
    di quel rank, cattura obbligatoria). Altrimenti ritorna tutte le combinazioni
    di 2+ carte di tavolo la cui somma dei rank è uguale a `rank`. Se nessuna
    cattura e' possibile, ritorna [0] (banca).
    """
    table_cards = list(iter_cards(table))

    direct = [c for c in table_cards if rank_of(c) == rank]
    if direct:
        mask = 0
        for c in direct:
            mask |= bit(c)
        return [mask]

    options: list[int] = []
    n = len(table_cards)
    for size in range(2, n + 1):
        for combo in combinations(table_cards, size):
            if sum(rank_of(c) for c in combo) == rank:
                mask = 0
                for c in combo:
                    mask |= bit(c)
                options.append(mask)

    if not options:
        return [0]
    return options


def capture_options_for_rank(table: int, rank: int) -> list[int]:
    """Wrapper pubblico di `_capture_options`, usato anche dagli strumenti
    di analisi/inferenza (non solo dalla generazione delle mosse legali)."""
    return _capture_options(table, rank)


def legal_actions(state: GameState) -> list[Action]:
    hand = state.hands[state.current_player]
    actions: list[Action] = []
    for card in iter_cards(hand):
        for capture in _capture_options(state.table, rank_of(card)):
            actions.append(Action(card=card, capture=capture))
    return actions


def _declined_scopa_ranks(table: int, played_rank: int) -> list[int]:
    """Rank (diversi da quello giocato) per cui, dato il tavolo attuale,
    giocare una carta di quel rank avrebbe svuotato il tavolo (scopa) - e che
    quindi il giocatore ha implicitamente rifiutato giocando `played_rank`."""
    if table == 0:
        return []
    declined = []
    for rank in range(1, 11):
        if rank == played_rank:
            continue
        if any(option == table for option in _capture_options(table, rank)):
            declined.append(rank)
    return declined


def apply_action(state: GameState, action: Action) -> tuple[GameState, bool]:
    """Applica un'azione allo stato corrente.

    Ritorna (nuovo_stato, is_scopa).
    """
    player = state.current_player
    team = team_of(player)

    new_hands = list(state.hands)
    new_hands[player] = remove_card(new_hands[player], action.card)

    captured = list(state.captured)
    scope = list(state.scope)
    last_capturer_team = state.last_capturer_team
    cards_left = state.cards_left - 1

    declined_scopa = list(state.declined_scopa)
    for rank in _declined_scopa_ranks(state.table, rank_of(action.card)):
        declined_scopa[player] |= 1 << (rank - 1)

    is_scopa = False

    if action.capture == 0:
        new_table = state.table | bit(action.card)
    else:
        new_table = state.table & ~action.capture
        captured[team] |= action.capture | bit(action.card)
        last_capturer_team = team
        if new_table == 0 and cards_left > 0:
            # Nessuna scopa sull'ultima giocata della mano.
            scope[team] += 1
            is_scopa = True

    if cards_left == 0 and new_table != 0 and last_capturer_team is not None:
        captured[last_capturer_team] |= new_table
        new_table = 0

    new_state = state.replace(
        hands=tuple(new_hands),
        table=new_table,
        captured=tuple(captured),
        last_capturer_team=last_capturer_team,
        scope=tuple(scope),
        current_player=(player + 1) % 4,
        cards_left=cards_left,
        history=state.history + ((player, action.card, action.capture),),
        declined_scopa=tuple(declined_scopa),
    )
    return new_state, is_scopa
