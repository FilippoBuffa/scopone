"""Strumenti di interpretabilita': per ogni mossa legale disponibile in un
dato momento, stima il valore dello stato risultante secondo il critico
allenato ("lo stimatore per la mossa successiva"), e ne calcola lo scarto
(mossa migliore - mossa peggiore) tra le alternative disponibili.

Uno scarto grande segnala un "momento critico": poche mosse sono buone,
sbagliare costa caro. Uno scarto piccolo indica che quasi ogni scelta va
bene lo stesso in quel momento - e' lo stesso principio con cui i
commentatori di scacchi dicono "qui la mossa era obbligata" o "qui invece
contava davvero scegliere bene".
"""

from __future__ import annotations

import torch

from ..engine import legal_actions
from ..rules import Action, apply_action
from ..state import GameState
from .features import encode_full_state
from .network import ActorCriticNet


def estimate_action_values(
    net: ActorCriticNet, state: GameState, player: int, device: torch.device | str = "cpu",
) -> dict[Action, float]:
    """Per ciascuna mossa legale del giocatore di turno, applica la mossa e
    valuta lo stato risultante col critico (dal punto di vista della sua
    squadra): una stima di quanto sia buona quella mossa secondo la rete."""
    device = torch.device(device)
    values: dict[Action, float] = {}
    for action in legal_actions(state):
        next_state, _is_scopa = apply_action(state, action)
        full_state_feat = torch.from_numpy(encode_full_state(next_state, player)).float().to(device)
        with torch.no_grad():
            value = net.value(full_state_feat)
        values[action] = float(value.item())
    return values


def critical_moment_spread(
    net: ActorCriticNet, state: GameState, player: int, device: torch.device | str = "cpu",
) -> float:
    """Scarto (mossa migliore - mossa peggiore) tra le stime di valore delle
    azioni legali disponibili in questo momento."""
    values = estimate_action_values(net, state, player, device)
    if len(values) <= 1:
        return 0.0
    return max(values.values()) - min(values.values())
