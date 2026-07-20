"""PIMC (Perfect Information Monte Carlo): ricerca con determinizzazione
sopra la rete allenata.

E' il "Tier 2" del piano: la letteratura mostra che per lo Scopone la forza
vera sta nella ricerca, non nella sola policy - Di Palma & Lanzi (IEEE ToG
2018, arXiv 1807.06813) hanno mostrato che ISMCTS batte tutte le strategie
esperte codificate, e l'approccio di AlphaHearts (PIMC + rete) porta lo
stesso schema ai giochi di prese con reti allenate.

Schema: al proprio turno, invece di fidarsi del singolo forward pass
dell'attore, l'agente
1. campiona `num_worlds` "mondi" (determinizzazioni): assegnazioni casuali
   delle carte non viste alle 3 mani nascoste, consistenti con TUTTA
   l'informazione pubblica (dimensioni delle mani dallo storico, carte gia'
   viste, prese, scope, ultima squadra a prendere);
2. in ciascun mondo prova ogni azione legale e la valuta:
   - modalita' "rollout": gioca la mano fino in fondo con la policy greedy
     della rete per TUTTI i posti e usa il punteggio reale finale (lento ma
     esatto in fondo alla mano);
   - modalita' "value": valuta lo stato successivo col critico CTDE (che in
     un mondo determinizzato vede legittimamente tutte le mani) - ~100x
     piu' veloce, adatto a generare dati di training in massa;
3. sceglie l'azione con la media migliore sui mondi.

La media sui mondi e' cio' che la sola policy non puo' fare: pesare
esplicitamente l'incertezza su dove stanno le carte nascoste.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from ..cards import FULL_DECK_MASK
from ..engine import Observation, is_terminal, legal_actions, observation
from ..rules import Action, apply_action
from ..scoring import score_hand
from ..state import NUM_PLAYERS, GameState, team_of
from .evaluate import Agent, greedy_agent
from .features import encode_full_state
from .network import ActorCriticNet

_HAND_SIZE = 10


def sample_world(obs: Observation, rng: random.Random) -> GameState:
    """Costruisce uno stato completo casuale consistente con cio' che
    `obs.player` puo' legittimamente sapere: le carte non viste vengono
    distribuite a caso alle 3 mani nascoste, rispettando le dimensioni reali
    delle mani (dedotte dallo storico pubblico)."""
    player = obs.player
    team = team_of(player)

    seen = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
    unseen = list(_iter_bits(FULL_DECK_MASK & ~seen))
    rng.shuffle(unseen)

    played_count = [0, 0, 0, 0]
    last_capturer_team = None
    for mover, _card, capture in obs.history:
        played_count[mover] += 1
        if capture:
            last_capturer_team = team_of(mover)

    hands = [0, 0, 0, 0]
    hands[player] = obs.own_hand
    cursor = 0
    for seat in range(NUM_PLAYERS):
        if seat == player:
            continue
        size = _HAND_SIZE - played_count[seat]
        for card in unseen[cursor:cursor + size]:
            hands[seat] |= 1 << card
        cursor += size
    assert cursor == len(unseen), "determinizzazione inconsistente con lo storico"

    captured = [0, 0]
    captured[team] = obs.captured_own_team
    captured[1 - team] = obs.captured_opponent_team
    scope = [0, 0]
    scope[team] = obs.scope_own_team
    scope[1 - team] = obs.scope_opponent_team

    return GameState(
        hands=tuple(hands),
        table=obs.table,
        captured=tuple(captured),
        last_capturer_team=last_capturer_team,
        scope=tuple(scope),
        current_player=obs.current_player,
        cards_left=obs.cards_left,
        history=obs.history,
        declined_scopa=obs.declined_scopa,
    )


def _iter_bits(mask: int):
    while mask:
        low = mask & (-mask)
        yield low.bit_length() - 1
        mask &= mask - 1


def _final_diff(state: GameState, team: int) -> float:
    breakdown = score_hand(state)
    return float(breakdown.points[team] - breakdown.points[1 - team])


def pimc_agent(
    net: ActorCriticNet,
    num_worlds: int = 32,
    mode: str = "rollout",
    device: torch.device | str = "cpu",
    rng: random.Random | None = None,
    prior_weight: float = 2.0,
) -> Agent:
    """Agente PIMC sopra `net`. `mode`: 'rollout' (forte, lento) o 'value'
    (veloce, usa il critico come valutatore dei mondi determinizzati).

    `prior_weight`: peso (in punti-partita per nat) del prior della policy,
    combinato col valore medio di ricerca come in AlphaZero/PUCT:
    `score_i = media_mondi_i + prior_weight * log_softmax(logits_attore)_i`.
    Ancora la scelta al ranking dell'attore (che e' allenato apposta per
    ordinare le azioni): con evidenza di ricerca piatta o rumorosa si
    ricade sulla scelta greedy, e la si scavalca solo quando i mondi
    campionati indicano una differenza di punti convincente. Senza questo
    ancoraggio, un valutatore debole (critico rumoroso, pochi mondi) rende
    la ricerca PEGGIORE della policy da sola - misurato empiricamente.
    `prior_weight=0` disattiva il prior (ricerca pura).

    Benchmark (checkpoint 128x2 del run PPO 500 iter, vs euristico, sedili
    duplicati): greedy 51.0% (+0.91, 300 mani); value+prior 32 mondi 55.3%
    (+1.25, 150 mani); rollout+prior 16 mondi 65.0% (+1.95, 60 mani). La
    modalita' rollout e' il maestro giusto per l'expert iteration."""
    if mode not in ("rollout", "value"):
        raise ValueError(f"mode sconosciuto: {mode!r}")
    device = torch.device(device)
    rng = rng if rng is not None else random.Random()
    greedy_move = greedy_agent(net, device)

    def evaluate_after(world_after: GameState, team: int) -> float:
        if is_terminal(world_after):
            return _final_diff(world_after, team)
        if mode == "rollout":
            state = world_after
            while not is_terminal(state):
                action = greedy_move(state, state.current_player)
                state, _is_scopa = apply_action(state, action)
            return _final_diff(state, team)
        # mode == "value": il critico e' stato allenato sui ritorni del
        # reward denso (potential shaping, cfr. selfplay.py), quindi stima
        # lo SWING RESIDUO (punti finali - potenziale corrente)/4 dal punto
        # di vista della squadra del giocatore di turno - NON il punteggio
        # finale. La stima del punteggio finale e' quindi il potenziale gia'
        # "incassato" nello stato piu' 4x il residuo del critico: senza il
        # termine di potenziale, un'azione che cattura subito verrebbe
        # sistematicamente sottovalutata (incassa ora, quindi le resta meno
        # residuo).
        mover = world_after.current_player
        feat = torch.from_numpy(encode_full_state(world_after, mover)).float().to(device)
        with torch.no_grad():
            value = float(net.value(feat).item())
        residual = value if team_of(mover) == team else -value
        return _final_diff(world_after, team) + 4.0 * residual

    def agent(state: GameState, player: int) -> Action:
        actions = legal_actions(state)
        if len(actions) == 1:
            return actions[0]
        obs = observation(state, player)
        team = team_of(player)

        totals = np.zeros(len(actions), dtype=np.float64)
        for _ in range(num_worlds):
            world = sample_world(obs, rng)
            for index, action in enumerate(actions):
                world_after, _is_scopa = apply_action(world, action)
                totals[index] += evaluate_after(world_after, team)
        scores = totals / num_worlds

        if prior_weight > 0.0:
            from .features import encode_action, encode_observation, unseen_by_rank

            state_feat = torch.from_numpy(encode_observation(obs)).float().to(device)
            known = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
            danger = unseen_by_rank(known)
            action_feats = torch.from_numpy(
                np.stack([encode_action(a, danger, obs.table) for a in actions]).astype(np.float32)
            ).to(device)
            with torch.no_grad():
                logits = net.actor_logits(state_feat, action_feats)
                log_prior = torch.log_softmax(logits, dim=-1).cpu().numpy()
            scores = scores + prior_weight * log_prior

        return actions[int(np.argmax(scores))]

    return agent
