"""Generazione di partite di self-play: la rete corrente controlla tutti e
4 i posti al tavolo e gioca mani complete campionando dalla propria policy
(non greedy, per mantenere esplorazione durante il training).

L'episodio e' la singola mano (decisione presa in fase 1): non si usa
`match.py` qui, si gioca direttamente con `engine.py`.

Pool di avversari storici: per una frazione delle mani (`pool_opponent_prob`),
una delle due squadre gioca con un checkpoint congelato pescato dal pool
invece che con la rete in allenamento - questo evita che la rete si alleni
sempre e solo contro l'ultima versione di se stessa (rischio di "inseguirsi
la coda" invece di migliorare stabilmente, osservato empiricamente: un
checkpoint puo' battere nettamente quello immediatamente precedente pur non
essendo affatto piu' forte in assoluto). Le mosse dell'avversario congelato
non vengono registrate per il training: si allena solo sulle decisioni della
squadra che usa la rete corrente.

Modalita' "due reti" (`play_one_hand_dual`/`generate_selfplay_batch_dual`,
usate da `train_dual.py`): invece di un'unica rete che gioca contro se
stessa, due reti distinte (tipicamente una per GPU) giocano l'una contro
l'altra dal vivo, ciascuna allenandosi sulle proprie traiettorie - stessa
mitigazione anti co-adattamento del pool, applicata pero' in modo
indipendente a ciascuna delle due squadre.

Reward denso via potential-based reward shaping: invece di assegnare tutto
il punteggio della mano in un unico blocco all'ultima giocata, ogni singola
mossa di un giocatore riceve come reward la variazione del "punteggio se la
mano finisse ora" (calcolato con le stesse regole di `scoring.score_hand`,
semplicemente applicate allo stato corrente invece che a quello terminale)
rispetto all'ultima volta che la sua squadra ha incassato un reward. Per
costruzione telescopica, la somma dei reward di una squadra su tutta la mano
resta identica al reward terminale di prima (nessuna distorsione della
policy ottima) - cambia solo QUANDO il segnale arriva, molto prima e molto
piu' spesso, il che dovrebbe accelerare l'apprendimento del critico.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch

from ..engine import is_terminal, legal_actions, new_deal, observation
from ..engine import step as engine_step
from ..scoring import score_hand
from ..state import team_of
from .evaluate import Agent, heuristic_agent
from .features import encode_action, encode_full_state, encode_observation, unseen_by_rank
from .network import ActorCriticNet


@dataclass
class Step:
    player: int
    state_feat: np.ndarray      # encode_observation(...) al momento della decisione
    action_feats: np.ndarray    # (N, ACTION_DIM), una riga per azione legale disponibile
    action_index: int           # indice dell'azione scelta tra le N legali
    old_log_prob: float         # log-probabilita' sotto la policy al momento della raccolta
    full_state_feat: np.ndarray  # encode_full_state(...): input del critico (CTDE)
    value: float                # stima del critico al momento della decisione (per l'advantage)
    reward: float = 0.0         # variazione di punteggio "online" attribuita a questa mossa


@dataclass
class Trajectory:
    player: int
    steps: list[Step] = field(default_factory=list)


def _select_action(net: ActorCriticNet, state, player: int, device: torch.device):
    obs = observation(state, player)
    state_feat_np = encode_observation(obs)
    state_feat = torch.from_numpy(state_feat_np).float().to(device)

    actions = legal_actions(state)
    known = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
    danger = unseen_by_rank(known)
    action_feats_np = np.stack([encode_action(a, danger, obs.table) for a in actions]).astype(np.float32)
    action_feats = torch.from_numpy(action_feats_np).float().to(device)

    full_state_feat_np = encode_full_state(state, player)
    full_state_feat = torch.from_numpy(full_state_feat_np).float().to(device)

    with torch.no_grad():
        logits = net.actor_logits(state_feat, action_feats)
        dist = torch.distributions.Categorical(logits=logits)
        action_idx = dist.sample()
        log_prob = dist.log_prob(action_idx)
        value = net.value(full_state_feat)

    step = Step(
        player=player,
        state_feat=state_feat_np,
        action_feats=action_feats_np,
        action_index=int(action_idx.item()),
        old_log_prob=float(log_prob.item()),
        full_state_feat=full_state_feat_np,
        value=float(value.item()),
    )
    return actions[step.action_index], step


def _sample_action_frozen(net: ActorCriticNet, state, player: int, device: torch.device):
    """Come `_select_action`, ma per un avversario congelato del pool: non
    costruisce uno Step (non si allena su queste mosse), campiona comunque
    dalla policy (non greedy) per mantenere varieta' nello stile avversario."""
    obs = observation(state, player)
    state_feat = torch.from_numpy(encode_observation(obs)).float().to(device)
    actions = legal_actions(state)
    known = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
    danger = unseen_by_rank(known)
    action_feats = torch.from_numpy(
        np.stack([encode_action(a, danger, obs.table) for a in actions]).astype(np.float32)
    ).to(device)
    with torch.no_grad():
        logits = net.actor_logits(state_feat, action_feats)
        action_idx = torch.distributions.Categorical(logits=logits).sample()
    return actions[int(action_idx.item())]


def _potential(state) -> float:
    """Punteggio (squadra 0 - squadra 1) se la mano finisse ora, usando le
    stesse regole di `score_hand` applicate allo stato corrente."""
    breakdown = score_hand(state)
    return float(breakdown.points[0] - breakdown.points[1])


def play_one_hand(
    net: ActorCriticNet,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    opponent_agent: Agent | None = None,
    opponent_team: int | None = None,
    return_final_state: bool = False,
) -> list[Trajectory]:
    """Gioca una mano intera. Se `opponent_agent` e' fornito, la squadra
    `opponent_team` gioca con quell'agente (rete congelata dal pool storico,
    o bot euristico) invece che con `net`; solo le traiettorie della squadra
    che usa `net` vengono raccolte (e quindi usate per il training). Ogni
    step registrato riceve un reward denso (variazione di potenziale rispetto
    all'ultima giocata della sua squadra); a fine mano un settlement finale
    garantisce che la somma dei reward di ciascuna squadra coincida
    esattamente col punteggio reale della mano."""
    device = torch.device(device)
    state = new_deal(seed=seed)
    per_player_steps: list[list[Step]] = [[], [], [], []]

    last_potential = {0: 0.0, 1: 0.0}
    last_step_for_team: dict[int, Step | None] = {0: None, 1: None}

    while not is_terminal(state):
        player = state.current_player
        if opponent_agent is not None and team_of(player) == opponent_team:
            action = opponent_agent(state, player)
            state, _info = engine_step(state, action)
        else:
            action, step = _select_action(net, state, player, device)
            per_player_steps[player].append(step)
            state, _info = engine_step(state, action)

            team = team_of(player)
            sign = 1.0 if team == 0 else -1.0
            current = _potential(state)
            step.reward = sign * (current - last_potential[team]) / 4.0
            last_potential[team] = current
            last_step_for_team[team] = step

    final_potential = _potential(state)
    for team in (0, 1):
        last_step = last_step_for_team[team]
        if last_step is not None and last_potential[team] != final_potential:
            sign = 1.0 if team == 0 else -1.0
            last_step.reward += sign * (final_potential - last_potential[team]) / 4.0

    trajectories = [
        Trajectory(player=player, steps=per_player_steps[player])
        for player in range(4)
        if per_player_steps[player]
    ]
    if return_final_state:
        return trajectories, state
    return trajectories


def generate_selfplay_batch(
    net: ActorCriticNet,
    num_hands: int,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    opponent_pool: list[ActorCriticNet] | None = None,
    pool_opponent_prob: float = 0.0,
    heuristic_opponent_prob: float = 0.0,
    fixed_opponent_agent: Agent | None = None,
) -> list[Trajectory]:
    """Se `opponent_pool` non e' vuoto, per ciascuna mano con probabilita'
    `pool_opponent_prob` una squadra (scelta a caso) gioca con un checkpoint
    campionato a caso dal pool invece che con `net`. Indipendentemente, con
    probabilita' `heuristic_opponent_prob` una squadra gioca invece con il
    bot euristico (`evaluate.heuristic_agent`): a differenza del pool (reti
    anch'esse in training, che non puniscono sempre gli stessi errori), e'
    una pressione punitiva costante e deterministica sugli errori "ovvi"
    (es. scartare un rank di cui restano molte copie nascoste su tavolo
    vuoto).

    `fixed_opponent_agent` (modalita' exploiter): se fornito, OGNI mano ha
    quell'agente come avversario su una squadra a caso - serve ad allenare
    una rete il cui unico compito e' battere un bersaglio congelato, la
    misura worst-case di robustezza del bersaglio."""
    rng = random.Random(seed)
    trajectories: list[Trajectory] = []
    for _ in range(num_hands):
        hand_seed = rng.randrange(2**31)

        opponent_agent: Agent | None = None
        opponent_team = None
        if fixed_opponent_agent is not None:
            opponent_agent = fixed_opponent_agent
            opponent_team = rng.choice((0, 1))
        elif rng.random() < heuristic_opponent_prob:
            opponent_agent = heuristic_agent()
            opponent_team = rng.choice((0, 1))
        elif opponent_pool and rng.random() < pool_opponent_prob:
            pool_net = rng.choice(opponent_pool)
            opponent_agent = lambda s, p, _net=pool_net: _sample_action_frozen(_net, s, p, device)
            opponent_team = rng.choice((0, 1))

        trajectories.extend(play_one_hand(
            net, seed=hand_seed, device=device,
            opponent_agent=opponent_agent, opponent_team=opponent_team,
        ))
    return trajectories


def _resolve_team_controller(
    net: ActorCriticNet,
    device: torch.device,
    pool: list[ActorCriticNet] | None,
    pool_opponent_prob: float,
    heuristic_opponent_prob: float,
    rng: random.Random,
):
    """Decide, per una singola squadra di UNA mano, se giochera' dal vivo con
    `net` (le mosse vengono registrate per il training) oppure con un
    avversario congelato (checkpoint del proprio pool, o bot euristico -
    mosse non registrate). Usato da `play_one_hand_dual` per applicare la
    mitigazione anti co-adattamento in modo indipendente a ciascuna delle due
    squadre (cfr. modulo docstring)."""
    roll = rng.random()
    if roll < heuristic_opponent_prob:
        return ("frozen", heuristic_agent())
    if pool and roll < heuristic_opponent_prob + pool_opponent_prob:
        pool_net = rng.choice(pool)
        return ("frozen", lambda s, p, _net=pool_net, _dev=device: _sample_action_frozen(_net, s, p, _dev))
    return ("live", net, device)


def play_one_hand_dual(
    net_a: ActorCriticNet,
    net_b: ActorCriticNet,
    device_a: torch.device | str,
    device_b: torch.device | str,
    seed: int | None = None,
    pool_a: list[ActorCriticNet] | None = None,
    pool_b: list[ActorCriticNet] | None = None,
    pool_opponent_prob: float = 0.0,
    heuristic_opponent_prob: float = 0.0,
    rng: random.Random | None = None,
) -> tuple[list[Trajectory], list[Trajectory]]:
    """Gioca una mano intera con `net_a` e `net_b` l'una contro l'altra dal
    vivo - a differenza di `play_one_hand`, dove al massimo UNA squadra puo'
    essere "viva" (le altre giocano con `net` o un avversario congelato),
    qui entrambe le squadre si allenano di norma, ciascuna sulle proprie
    traiettorie e sul proprio device.

    Quale rete gioca quale squadra viene estratto a caso AD OGNI MANO: il
    motore ha una forte asimmetria di posizione (il giocatore 0 apre sempre
    su tavolo vuoto, la squadra 1 chiude la mano e incassa le carte rimaste
    in tavola - cfr. `evaluate.play_match`), e con squadre fisse ciascuna
    rete vedrebbe solo meta' delle situazioni di gioco, con reward
    sistematicamente sbilanciati. Le traiettorie ritornate sono raggruppate
    per RETE (prima quelle di `net_a`, poi quelle di `net_b`), qualunque
    squadra abbiano giocato.

    Mitigazione anti co-adattamento: se le due reti giocassero SOLO l'una
    contro l'altra rischierebbero di convergere su una coppia di strategie
    strette, forti solo l'una contro l'altra (lo stesso rischio, per una
    coppia di reti, del "inseguirsi la coda" gia' documentato sopra per il
    self-play contro l'ultima versione di se stessi). Percio', indipendente-
    mente per ciascuna squadra, `_resolve_team_controller` puo' sostituire la
    rete dal vivo con un checkpoint del proprio pool storico o col bot
    euristico."""
    device_a = torch.device(device_a)
    device_b = torch.device(device_b)
    rng = rng if rng is not None else random.Random(seed)
    state = new_deal(seed=seed)

    team_of_a = rng.choice((0, 1))
    team_of_b = 1 - team_of_a
    controllers = {
        team_of_a: _resolve_team_controller(net_a, device_a, pool_a, pool_opponent_prob, heuristic_opponent_prob, rng),
        team_of_b: _resolve_team_controller(net_b, device_b, pool_b, pool_opponent_prob, heuristic_opponent_prob, rng),
    }

    per_player_steps: list[list[Step]] = [[], [], [], []]
    last_potential = {0: 0.0, 1: 0.0}
    last_step_for_team: dict[int, Step | None] = {0: None, 1: None}

    while not is_terminal(state):
        player = state.current_player
        team = team_of(player)
        controller = controllers[team]
        if controller[0] == "live":
            _, net, device = controller
            action, step = _select_action(net, state, player, device)
            per_player_steps[player].append(step)
            state, _info = engine_step(state, action)

            sign = 1.0 if team == 0 else -1.0
            current = _potential(state)
            step.reward = sign * (current - last_potential[team]) / 4.0
            last_potential[team] = current
            last_step_for_team[team] = step
        else:
            _, agent = controller
            action = agent(state, player)
            state, _info = engine_step(state, action)

    final_potential = _potential(state)
    for team in (0, 1):
        last_step = last_step_for_team[team]
        if last_step is not None and last_potential[team] != final_potential:
            sign = 1.0 if team == 0 else -1.0
            last_step.reward += sign * (final_potential - last_potential[team]) / 4.0

    trajectories_a = [
        Trajectory(player=p, steps=per_player_steps[p])
        for p in (team_of_a, team_of_a + 2) if per_player_steps[p]
    ]
    trajectories_b = [
        Trajectory(player=p, steps=per_player_steps[p])
        for p in (team_of_b, team_of_b + 2) if per_player_steps[p]
    ]
    return trajectories_a, trajectories_b


def generate_selfplay_batch_dual(
    net_a: ActorCriticNet,
    net_b: ActorCriticNet,
    num_hands: int,
    seed: int | None = None,
    device_a: torch.device | str = "cpu",
    device_b: torch.device | str = "cpu",
    pool_a: list[ActorCriticNet] | None = None,
    pool_b: list[ActorCriticNet] | None = None,
    pool_opponent_prob: float = 0.0,
    heuristic_opponent_prob: float = 0.0,
) -> tuple[list[Trajectory], list[Trajectory]]:
    """Come `generate_selfplay_batch`, ma per `train_dual.py`: `net_a` e
    `net_b` giocano l'una contro l'altra dal vivo per l'intero batch (con la
    mitigazione anti co-adattamento di `play_one_hand_dual`), invece che
    ciascuna contro se stessa."""
    rng = random.Random(seed)
    trajectories_a: list[Trajectory] = []
    trajectories_b: list[Trajectory] = []
    for _ in range(num_hands):
        hand_seed = rng.randrange(2**31)
        traj_a, traj_b = play_one_hand_dual(
            net_a, net_b, device_a, device_b, seed=hand_seed,
            pool_a=pool_a, pool_b=pool_b,
            pool_opponent_prob=pool_opponent_prob,
            heuristic_opponent_prob=heuristic_opponent_prob,
            rng=rng,
        )
        trajectories_a.extend(traj_a)
        trajectories_b.extend(traj_b)
    return trajectories_a, trajectories_b
