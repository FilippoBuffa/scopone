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

from ..cards import FULL_DECK_MASK, rank_of
from ..engine import Observation, is_terminal, legal_actions, observation
from ..rules import Action, apply_action
from ..scoring import score_hand
from ..state import NUM_PLAYERS, GameState, team_of
from .evaluate import Agent, greedy_agent
from .features import encode_full_state
from .network import ActorCriticNet

_HAND_SIZE = 10


def sample_world(
    obs: Observation, rng: random.Random, belief_probs: "np.ndarray | None" = None,
) -> GameState:
    """Costruisce uno stato completo casuale consistente con cio' che
    `obs.player` puo' legittimamente sapere: le carte non viste vengono
    distribuite alle 3 mani nascoste rispettando le dimensioni reali delle
    mani (dedotte dallo storico pubblico).

    `belief_probs` (opzionale): matrice (NUM_CARDS, 3) di probabilita' per
    carta sui 3 posti nascosti RELATIVI a `obs.player` (1=prossimo
    avversario, 2=compagno, 3=avversario precedente - l'output softmax di
    `net.belief_logits`). Se fornita, l'assegnazione delle carte e'
    campionata in proporzione al belief (rispettando le capacita' residue
    dei posti) invece che uniforme: mondi calibrati sull'inferenza appresa,
    non solo sull'informazione dura."""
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

    hidden_seats = [(player + i) % NUM_PLAYERS for i in (1, 2, 3)]
    capacity = {seat: _HAND_SIZE - played_count[seat] for seat in hidden_seats}
    assert sum(capacity.values()) == len(unseen), "determinizzazione inconsistente con lo storico"

    hands = [0, 0, 0, 0]
    hands[player] = obs.own_hand

    if belief_probs is None:
        cursor = 0
        for seat in hidden_seats:
            for card in unseen[cursor:cursor + capacity[seat]]:
                hands[seat] |= 1 << card
            cursor += capacity[seat]
    else:
        # campionamento sequenziale pesato dal belief, con vincolo esatto
        # sulle capacita' (approssimazione della distribuzione congiunta:
        # esatta carta per carta, condizionata alle capacita' residue)
        for card in unseen:
            weights = [
                float(belief_probs[card, i]) if capacity[seat] > 0 else 0.0
                for i, seat in enumerate(hidden_seats)
            ]
            total = sum(weights)
            if total <= 0.0:
                weights = [float(capacity[seat] > 0) for seat in hidden_seats]
                total = sum(weights)
            pick = rng.random() * total
            cumulative = 0.0
            chosen = hidden_seats[-1]
            for weight, seat in zip(weights, hidden_seats):
                cumulative += weight
                if pick <= cumulative:
                    chosen = seat
                    break
            hands[chosen] |= 1 << card
            capacity[chosen] -= 1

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


def _declined_scopa_log_weight(
    world: GameState, obs: Observation, penalty: float,
) -> float:
    """Log-peso del mondo in base alle scope rifiutate: per ogni carta di
    una mano nascosta il cui rank e' tra quelli che quel posto ha rifiutato
    di usare per una scopa, il mondo viene penalizzato di `penalty` (in log).
    Un rifiuto non e' una prova (rifiutare e' permesso), quindi si pesa, non
    si rigetta."""
    log_weight = 0.0
    for seat in range(4):
        if seat == obs.player:
            continue
        mask = obs.declined_scopa[seat]
        if not mask:
            continue
        for card in _iter_bits(world.hands[seat]):
            if mask & (1 << (rank_of(card) - 1)):
                log_weight -= penalty
    return log_weight


def _history_log_likelihood(
    world: GameState, obs: Observation, net: ActorCriticNet,
    device: torch.device, greedy_probs_cache: dict,
) -> float:
    """Log-verosimiglianza dello storico osservato sotto la policy, nel mondo
    candidato (idea di DeltaDou/Suphx): si ricostruisce la smazzata iniziale
    implicata dal mondo (mano corrente + carte gia' giocate), si rigioca lo
    storico e per ogni mossa dei giocatori NASCOSTI si accumula la
    log-probabilita' che la policy assegna alla mossa realmente giocata. Le
    mosse proprie hanno la stessa probabilita' in ogni mondo e si saltano.
    Mondi in cui gli avversari "avrebbero dovuto" giocare diversamente da
    come hanno fatto ricevono peso basso."""
    played_by = [0, 0, 0, 0]
    for mover, card, _capture in obs.history:
        played_by[mover] |= 1 << card

    initial_hands = tuple(world.hands[p] | played_by[p] for p in range(4))
    state = GameState(
        hands=initial_hands, table=0, captured=(0, 0), last_capturer_team=None,
        scope=(0, 0), current_player=obs.history[0][0] if obs.history else 0,
        cards_left=40,
    )

    log_lik = 0.0
    for mover, card, capture in obs.history:
        played = Action(card=card, capture=capture)
        if mover != obs.player:
            actions = legal_actions(state)
            if len(actions) > 1:
                # cache per (stato pubblico, mano del mover): mondi diversi
                # producono spesso gli stessi information set parziali
                key = (state.hands[mover], state.table, mover, len(state.history))
                probs = greedy_probs_cache.get(key)
                if probs is None:
                    from .features import encode_action, encode_observation, unseen_by_rank

                    mover_obs = observation(state, mover)
                    state_feat = torch.from_numpy(encode_observation(mover_obs)).float().to(device)
                    known = (mover_obs.own_hand | mover_obs.table
                             | mover_obs.captured_own_team | mover_obs.captured_opponent_team)
                    danger = unseen_by_rank(known)
                    action_feats = torch.from_numpy(np.stack(
                        [encode_action(a, danger, mover_obs.table) for a in actions]
                    ).astype(np.float32)).to(device)
                    with torch.no_grad():
                        logits = net.actor_logits(state_feat, action_feats)
                        log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
                    probs = {a: float(lp) for a, lp in zip(actions, log_probs)}
                    greedy_probs_cache[key] = probs
                log_lik += probs.get(played, -20.0)
        state, _is_scopa = apply_action(state, played)
    return log_lik


def pimc_scores(
    net: ActorCriticNet,
    state: GameState,
    player: int,
    num_worlds: int = 32,
    mode: str = "rollout",
    device: torch.device | str = "cpu",
    rng: random.Random | None = None,
    prior_weight: float = 2.0,
    declined_penalty: float = 1.2,
    likelihood_weighting: bool = False,
    belief_sampling: bool = False,
) -> tuple[list, np.ndarray]:
    """Ritorna (azioni_legali, punteggio_per_azione) - il cuore del PIMC,
    esposto separatamente da `pimc_agent` perche' l'expert iteration ha
    bisogno dei punteggi (per i target soft), non solo dell'argmax.

    Ponderazione dei mondi (P1 del piano di miglioramento): un mondo NON e'
    solo "consistente con l'informazione dura" - il comportamento osservato
    lo rende piu' o meno plausibile. Due segnali, combinati in log-spazio e
    normalizzati softmax sui mondi campionati:
    - `declined_penalty`: penalita' per ogni carta nascosta di un rank che
      quel posto ha rifiutato di usare per una scopa (informazione gia' data
      alla rete come feature, prima ignorata dal campionatore);
    - `likelihood_weighting`: log-verosimiglianza dell'intero storico sotto
      la policy (costoso: ~|storico| forward per mondo; da usare in gioco
      "serio" e nei benchmark, non nella generazione dati di massa).

    `belief_sampling`: campiona i mondi dalla testa di belief della rete
    (probabilita' per carta sul posto nascosto che la tiene) invece che
    uniformi - richiede una rete ALLENATA con la loss di belief
    (--belief-coef > 0); sui checkpoint pre-belief la testa e' casuale e
    va lasciato spento.

    `prior_weight`: ancoraggio PUCT al ranking dell'attore, cfr. sotto in
    `pimc_agent`."""
    if mode not in ("rollout", "value"):
        raise ValueError(f"mode sconosciuto: {mode!r}")
    device = torch.device(device)
    rng = rng if rng is not None else random.Random()
    greedy_move = greedy_agent(net, device)

    actions = legal_actions(state)
    obs = observation(state, player)
    team = team_of(player)

    def evaluate_after(world_after: GameState) -> float:
        if is_terminal(world_after):
            return _final_diff(world_after, team)
        if mode == "rollout":
            rollout_state = world_after
            while not is_terminal(rollout_state):
                action = greedy_move(rollout_state, rollout_state.current_player)
                rollout_state, _is_scopa = apply_action(rollout_state, action)
            return _final_diff(rollout_state, team)
        # mode == "value": il critico e' stato allenato sui ritorni del
        # reward denso (potential shaping, cfr. selfplay.py), quindi stima
        # lo SWING RESIDUO (punti finali - potenziale corrente)/4 dal punto
        # di vista della squadra del giocatore di turno - NON il punteggio
        # finale. Stima finale = potenziale gia' incassato + 4x residuo:
        # senza il termine di potenziale, un'azione che cattura subito
        # verrebbe sistematicamente sottovalutata.
        mover = world_after.current_player
        feat = torch.from_numpy(encode_full_state(world_after, mover)).float().to(device)
        with torch.no_grad():
            value = float(net.value(feat).item())
        residual = value if team_of(mover) == team else -value
        return _final_diff(world_after, team) + 4.0 * residual

    if len(actions) == 1:
        return actions, np.zeros(1)

    belief_probs = None
    if belief_sampling:
        from .features import encode_observation

        obs_feat = torch.from_numpy(encode_observation(obs)).float().to(device)
        with torch.no_grad():
            belief_probs = torch.softmax(net.belief_logits(obs_feat), dim=-1).cpu().numpy()

    values = np.zeros((num_worlds, len(actions)), dtype=np.float64)
    log_weights = np.zeros(num_worlds, dtype=np.float64)
    likelihood_cache: dict = {}
    for w in range(num_worlds):
        world = sample_world(obs, rng, belief_probs=belief_probs)
        if declined_penalty > 0.0:
            log_weights[w] += _declined_scopa_log_weight(world, obs, declined_penalty)
        if likelihood_weighting:
            log_weights[w] += _history_log_likelihood(world, obs, net, device, likelihood_cache)
        for index, action in enumerate(actions):
            world_after, _is_scopa = apply_action(world, action)
            values[w, index] = evaluate_after(world_after)

    weights = np.exp(log_weights - log_weights.max())
    weights_sum = weights.sum()
    if weights_sum <= 0 or not np.isfinite(weights_sum):
        weights = np.ones(num_worlds)
        weights_sum = float(num_worlds)
    scores = (weights[:, None] * values).sum(axis=0) / weights_sum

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

    return actions, scores


def pimc_agent(
    net: ActorCriticNet,
    num_worlds: int = 32,
    mode: str = "rollout",
    device: torch.device | str = "cpu",
    rng: random.Random | None = None,
    prior_weight: float = 2.0,
    declined_penalty: float = 1.2,
    likelihood_weighting: bool = False,
    belief_sampling: bool = False,
) -> Agent:
    """Agente PIMC sopra `net`: argmax di `pimc_scores`. `mode`: 'rollout'
    (forte, lento) o 'value' (veloce, critico come valutatore).

    `prior_weight`: peso (in punti-partita per nat) del prior della policy,
    combinato col valore medio di ricerca come in AlphaZero/PUCT:
    `score_i = media_pesata_mondi_i + prior_weight * log_softmax(logits)_i`.
    Ancora la scelta al ranking dell'attore: con evidenza di ricerca piatta
    o rumorosa si ricade sulla scelta greedy, e la si scavalca solo quando i
    mondi indicano una differenza convincente. Senza ancoraggio, un
    valutatore debole rende la ricerca PEGGIORE della policy da sola
    (misurato). `prior_weight=0` = ricerca pura.

    NOTA sui benchmark: i numeri preliminari (greedy 51.0% su 300 mani;
    value+prior 55.3% su 150; rollout+prior 65.0% su 60) hanno intervalli di
    confidenza larghi e variavano piu' fattori insieme - per confronti seri
    usare `python -m scopone.rl.tournament` (>=300 coppie duplicate, CI,
    una variabile alla volta)."""
    rng = rng if rng is not None else random.Random()

    def agent(state: GameState, player: int) -> Action:
        actions, scores = pimc_scores(
            net, state, player, num_worlds=num_worlds, mode=mode, device=device,
            rng=rng, prior_weight=prior_weight, declined_penalty=declined_penalty,
            likelihood_weighting=likelihood_weighting, belief_sampling=belief_sampling,
        )
        return actions[int(np.argmax(scores))]

    return agent
