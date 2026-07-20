"""API di alto livello del motore, pensata per essere usata da un futuro
loop di RL (self-play, valutazione di un agente, ecc.).
"""

from __future__ import annotations

from dataclasses import dataclass

from .rules import Action, apply_action, legal_actions
from .scoring import ScoreBreakdown, score_hand
from .state import GameState, new_deal, team_of

__all__ = [
    "Action",
    "GameState",
    "ScoreBreakdown",
    "Observation",
    "new_deal",
    "legal_actions",
    "step",
    "is_terminal",
    "result",
    "observation",
    "full_observation",
]


@dataclass(frozen=True)
class Observation:
    """Vista dello stato limitata a cio' che un giocatore puo' legittimamente
    conoscere: la propria mano, il tavolo, le prese/scope aggregate per
    squadra (propria e avversaria), di chi e' il turno, quante carte
    restano in gioco, e lo storico pubblico di chi ha giocato quale carta
    finora in questa mano. NON include le mani degli altri giocatori.
    """

    player: int
    own_hand: int
    table: int
    captured_own_team: int
    captured_opponent_team: int
    scope_own_team: int
    scope_opponent_team: int
    current_player: int
    cards_left: int
    history: tuple[tuple[int, int, int], ...] = ()
    # per ciascun giocatore (0..3), bitmask a 10 bit dei rank per cui ha
    # rifiutato un'occasione di scopa disponibile (cfr. GameState.declined_scopa).
    declined_scopa: tuple[int, int, int, int] = (0, 0, 0, 0)


def step(state: GameState, action: Action) -> tuple[GameState, dict]:
    """Applica un'azione. Ritorna (nuovo_stato, info) con info={"is_scopa": bool}."""
    new_state, is_scopa = apply_action(state, action)
    return new_state, {"is_scopa": is_scopa}


def is_terminal(state: GameState) -> bool:
    return state.cards_left == 0


def result(state: GameState) -> tuple[int, int]:
    """Punteggio finale (punti_squadra_0, punti_squadra_1). Richiede stato terminale."""
    return score_hand(state).points


def observation(state: GameState, player: int) -> Observation:
    team = team_of(player)
    opponent = 1 - team
    return Observation(
        player=player,
        own_hand=state.hands[player],
        table=state.table,
        captured_own_team=state.captured[team],
        captured_opponent_team=state.captured[opponent],
        scope_own_team=state.scope[team],
        scope_opponent_team=state.scope[opponent],
        current_player=state.current_player,
        cards_left=state.cards_left,
        history=state.history,
        declined_scopa=state.declined_scopa,
    )


def full_observation(state: GameState) -> GameState:
    """Stato completo (informazione privilegiata), per un eventuale training
    centralizzato futuro. Lo stato e' gia' immutabile."""
    return state
