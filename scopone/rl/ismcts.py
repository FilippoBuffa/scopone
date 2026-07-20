"""SO-ISMCTS (Single-Observer Information Set MCTS) senza rete.

E' la baseline pubblicata per lo Scopone (Di Palma & Lanzi, IEEE ToG 2018,
arXiv 1807.06813: ISMCTS batte tutte le strategie esperte codificate) - la
pietra di paragone che mancava al torneo: finche' il nostro agente non
gioca contro un ISMCTS con budget serio, non sappiamo se siamo sopra o
sotto lo stato dell'arte del gioco.

Schema (Cowling, Powley & Whitehouse 2012):
- un SOLO albero, indicizzato dalle azioni (non dagli stati): ogni nodo
  rappresenta l'information set raggiunto da quella sequenza di azioni;
- ad ogni iterazione si campiona una determinizzazione alla radice
  (`pimc.sample_world`) e la si usa per scendere nell'albero: le azioni
  legali variano da mondo a mondo, quindi la selezione UCB usa il conteggio
  di DISPONIBILITA' (quante volte l'azione era legale quando si e' passati
  di qui), non le visite del padre;
- espansione di una azione non ancora provata, rollout uniforme fino a fine
  mano, backup del punteggio (squadra0 - squadra1) su tutto il percorso.

Nessuna rete coinvolta: e' volutamente il riferimento "classico"."""

from __future__ import annotations

import math
import random

from ..engine import is_terminal, legal_actions, observation
from ..rules import Action, apply_action
from ..scoring import score_hand
from ..state import GameState, team_of
from .evaluate import Agent
from .pimc import sample_world


class _Node:
    __slots__ = ("children", "visits", "total", "availability")

    def __init__(self):
        self.children: dict[Action, _Node] = {}
        self.visits = 0        # quante volte questa azione e' stata percorsa
        self.total = 0.0       # somma dei punteggi (squadra0 - squadra1) incassati
        self.availability = 0  # quante volte questa azione era legale al passaggio


def _rollout(state: GameState, rng: random.Random) -> float:
    while not is_terminal(state):
        action = rng.choice(legal_actions(state))
        state, _is_scopa = apply_action(state, action)
    breakdown = score_hand(state)
    return float(breakdown.points[0] - breakdown.points[1])


def ismcts_agent(
    iterations: int = 1000,
    exploration: float = 2.5,
    rng: random.Random | None = None,
) -> Agent:
    """`iterations`: determinizzazioni+discese per mossa (budget). Lanzi e
    colleghi usano budget nell'ordine delle migliaia. `exploration`: costante
    UCB, in scala punti-partita (il punteggio di una mano e' tipicamente
    entro +/-10)."""
    rng = rng if rng is not None else random.Random()

    def agent(state: GameState, player: int) -> Action:
        root_actions = legal_actions(state)
        if len(root_actions) == 1:
            return root_actions[0]

        obs = observation(state, player)
        root = _Node()

        for _ in range(iterations):
            world = sample_world(obs, rng)
            node = root
            path: list[tuple[_Node, int]] = []  # (nodo_figlio, team del mover)

            # selezione + espansione
            current = world
            expanded = False
            while not is_terminal(current) and not expanded:
                mover_team = team_of(current.current_player)
                legal = legal_actions(current)
                for action in legal:
                    child = node.children.get(action)
                    if child is None:
                        node.children[action] = child = _Node()
                    child.availability += 1

                untried = [a for a in legal if node.children[a].visits == 0]
                if untried:
                    action = rng.choice(untried)
                    expanded = True
                else:
                    def ucb(a: Action) -> float:
                        child = node.children[a]
                        sign = 1.0 if mover_team == 0 else -1.0
                        exploit = sign * child.total / child.visits
                        explore = exploration * math.sqrt(
                            math.log(child.availability) / child.visits)
                        return exploit + explore
                    action = max(legal, key=ucb)

                child = node.children[action]
                path.append((child, mover_team))
                current, _is_scopa = apply_action(current, action)
                node = child

            reward = _rollout(current, rng)

            for child, _mover_team in path:
                child.visits += 1
                child.total += reward

        # scelta finale: azione piu' visitata alla radice (robusta al rumore
        # dei valori, standard MCTS)
        return max(root_actions, key=lambda a: root.children[a].visits)

    return agent
