"""Valutazione: fa giocare due agenti l'uno contro l'altro su `num_hands`
mani indipendenti (sedili alternati mano per mano, cfr. `play_match`) e
riporta chi vince quante volte.

Un "agente" e' una qualunque funzione `(state, player) -> Action`. Questo
rende `play_match` riusabile sia per "rete allenata vs random" (misura se il
training produce un agente migliore del caso) sia per "checkpoint vs
checkpoint" (misura se il training migliora l'agente nel tempo, confronto
molto piu' severo dato che battere il random e' un traguardo basso) sia per
"rete vs euristica" (un avversario di buon senso, molto piu' severo del
random, senza dover dipendere da codice esterno che non esiste online).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from ..cards import (
    DENARI,
    PRIMIERA_VALUE,
    SETTEBELLO,
    bit,
    cards_of_suit_mask,
    count,
    has_card,
    iter_cards,
    rank_of,
)
from ..engine import GameState, is_terminal, legal_actions, new_deal, observation
from ..engine import step as engine_step
from ..rules import Action, apply_action
from ..scoring import score_hand
from ..state import team_of
from .features import encode_action, encode_observation, unseen_by_rank
from .network import ActorCriticNet

# Man mano che `features.py` guadagna nuovi blocchi di feature (es. "scopa
# rifiutata", poi "copie non viste per rank"), i checkpoint gia' salvati in
# `checkpoints/`/`checkpoints_pool/` restano indietro di larghezza rispetto
# alla rete corrente. Per obs/full_state i blocchi nuovi vengono sempre
# aggiunti subito prima dei 3 scalari finali (scope_own, scope_opponent,
# cards_left); per l'action encoding, in coda. `_upgrade_legacy_state_dict`
# inserisce colonne di peso a zero nel punto giusto per qualunque deficit di
# larghezza, cosi' i pesi allenati restano allineati alle feature originali
# e i nuovi input (mai visti da quel checkpoint) risultano semplicemente
# ignorati - non un errore di forma.
_LEGACY_TRAILING_SCALARS = 3
_PAD_BEFORE_TRAILING_SCALARS = ("torso.0.weight", "critic_torso.0.weight")
_PAD_AT_END = ("action_encoder.0.weight",)


def _upgrade_legacy_state_dict(state_dict: dict, reference: dict) -> dict:
    """Adatta un checkpoint allenato con una versione piu' vecchia delle
    feature alla forma attuale della rete (`reference`, tipicamente
    `ActorCriticNet().state_dict()`). No-op per le chiavi gia' della
    larghezza attesa."""
    for key in _PAD_BEFORE_TRAILING_SCALARS:
        weight = state_dict[key]
        deficit = reference[key].shape[1] - weight.shape[1]
        if deficit <= 0:
            continue
        split = weight.shape[1] - _LEGACY_TRAILING_SCALARS
        pad = torch.zeros(weight.shape[0], deficit, dtype=weight.dtype)
        state_dict[key] = torch.cat([weight[:, :split], pad, weight[:, split:]], dim=1)
    for key in _PAD_AT_END:
        weight = state_dict[key]
        deficit = reference[key].shape[1] - weight.shape[1]
        if deficit <= 0:
            continue
        pad = torch.zeros(weight.shape[0], deficit, dtype=weight.dtype)
        state_dict[key] = torch.cat([weight, pad], dim=1)
    return state_dict

Agent = Callable[[GameState, int], Action]

_DENARI_MASK = cards_of_suit_mask(DENARI)


@dataclass
class EvalResult:
    num_hands: int
    wins: int
    losses: int
    ties: int
    avg_score_diff: float

    @property
    def win_rate(self) -> float:
        return self.wins / self.num_hands

    def win_rate_ci(self, z: float = 1.96) -> tuple[float, float]:
        """Intervallo di confidenza (Wilson, default 95%) sul win rate.
        Da riportare SEMPRE accanto al win rate: su 100 mani l'intervallo e'
        largo ~±10 punti percentuali - piu' di una volta un "miglioramento"
        letto su campioni piccoli si e' rivelato rumore (cfr.
        docs/APPROCCIO.md §5.2)."""
        n = self.num_hands
        if n == 0:
            return (0.0, 1.0)
        p = self.win_rate
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        margin = (z / denom) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
        return (max(0.0, centre - margin), min(1.0, centre + margin))

    def summary(self) -> str:
        low, high = self.win_rate_ci()
        return (
            f"win_rate={self.win_rate:.1%} (CI95 {low:.1%}-{high:.1%}) "
            f"avg_score_diff={self.avg_score_diff:+.2f} "
            f"(W{self.wins}/L{self.losses}/T{self.ties} su {self.num_hands})"
        )


def greedy_agent(net: ActorCriticNet, device: torch.device | str = "cpu") -> Agent:
    """Agente che gioca sempre l'azione con logit piu' alto (nessuna
    esplorazione) - la modalita' "seria" di una rete allenata."""
    device = torch.device(device)

    def agent(state: GameState, player: int) -> Action:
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
        return actions[int(torch.argmax(logits).item())]

    return agent


def random_agent(rng: random.Random) -> Agent:
    def agent(state: GameState, player: int) -> Action:
        return rng.choice(legal_actions(state))

    return agent


def _heuristic_score(state: GameState, action: Action) -> float:
    """Punteggio di buon senso per una mossa candidata: preferisce catturare
    (piu' carte, denari, primiera, settebello, scope), ed evita di lasciare
    il tavolo in uno stato facilmente sfruttabile (una sola carta scoperta
    e' un bersaglio comodo per il prossimo di turno - lo stesso principio
    di cui parlavamo a proposito della mossa del Re di Coppe)."""
    next_state, is_scopa = apply_action(state, action)
    score = 0.0

    if action.capture:
        captured_now = action.capture | bit(action.card)
        score += 2.0 * count(captured_now)
        score += 3.0 * count(captured_now & _DENARI_MASK)
        score += 0.2 * sum(PRIMIERA_VALUE[rank_of(c)] for c in iter_cards(captured_now))
        if has_card(captured_now, SETTEBELLO):
            score += 15.0
        if is_scopa:
            score += 20.0
    else:
        # banca: meglio scartare una carta bassa (vale meno per la primiera
        # e serve meno agli avversari per combinazioni a somma).
        score -= 0.5 * rank_of(action.card)

    if count(next_state.table) == 1:
        score -= 5.0  # lascia un bersaglio facile al prossimo di turno

    return score


def heuristic_agent() -> Agent:
    """Bot rule-based di buon senso Scopone (non un vero motore di ricerca):
    molto piu' severo del random come avversario di valutazione, senza
    dipendere da codice esterno (nessuna implementazione "esperta" e'
    disponibile pubblicamente per lo Scopone)."""

    def agent(state: GameState, player: int) -> Action:
        actions = legal_actions(state)
        return max(actions, key=lambda a: _heuristic_score(state, a))

    return agent


def _infer_architecture(state_dict: dict) -> dict:
    """Deduce gli iperparametri architetturali (larghezza/profondita' del
    torso, dimensioni di action encoder e scorer) dalle forme dei pesi, cosi'
    che un checkpoint salvato con un'architettura diversa dai default attuali
    (es. la rete 128-dim a 2 strati delle prime run) venga caricato sulla
    SUA architettura invece di fallire contro i default correnti."""
    num_torso_layers = sum(1 for k in state_dict if k.startswith("torso.") and k.endswith(".weight"))
    return dict(
        hidden_dim=state_dict["torso.0.weight"].shape[0],
        num_torso_layers=num_torso_layers,
        action_embed_dim=state_dict["action_encoder.0.weight"].shape[0],
        scorer_hidden_dim=state_dict["scorer.0.weight"].shape[0],
    )


def load_checkpoint(path: str, device: torch.device | str = "cpu") -> ActorCriticNet:
    state_dict = torch.load(path, map_location="cpu")
    net = ActorCriticNet(**_infer_architecture(state_dict))
    state_dict = _upgrade_legacy_state_dict(state_dict, net.state_dict())
    # strict=False: i checkpoint precedenti alla testa di belief non hanno le
    # sue chiavi - la testa resta inizializzata a caso (le sue predizioni
    # sono inservibili su quei checkpoint: non usare belief_sampling con
    # reti pre-belief). Le forme delle chiavi presenti restano verificate.
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    assert not unexpected, f"chiavi inattese nel checkpoint: {unexpected}"
    assert all(k.startswith("belief_head.") for k in missing), \
        f"chiavi mancanti non-belief nel checkpoint: {missing}"
    net.eval()
    return net.to(device)


def play_match(
    first_agent: Agent, second_agent: Agent, num_hands: int = 200, seed: int | None = None,
    alternate_seats: bool = True,
) -> EvalResult:
    """Fa giocare i due agenti su `num_hands` mani; vittorie e differenza
    punti sono SEMPRE dal punto di vista di `first_agent`.

    Di default ogni smazzata viene giocata DUE volte, a sedili invertiti
    (stile "duplicate" del bridge): mani pari `first_agent` e' la squadra 0,
    mani dispari la stessa smazzata si rigioca con i sedili scambiati. Il
    motore ha una forte asimmetria strutturale di posizione: il giocatore 0
    apre sempre su tavolo vuoto e la squadra 1 chiude la mano incassando le
    carte rimaste in tavola (cfr. `rules.apply_action`) - misurato ~34% di
    vittorie per la squadra 0 tra due agenti IDENTICI. Senza alternanza ogni
    confronto sottostima sistematicamente di ~10-15 punti percentuali
    l'agente in squadra 0; rigiocare la stessa smazzata (invece di alternare
    su smazzate fresche) cancella in coppia anche la fortuna della smazzata,
    riducendo la varianza. `alternate_seats=False` mantiene il comportamento
    a sedili fissi su smazzate sempre nuove (utile solo per diagnosticare
    l'asimmetria stessa)."""
    deal_rng = random.Random(seed)
    wins = losses = ties = 0
    score_diffs = []

    deal_seed = None
    for hand_index in range(num_hands):
        if hand_index % 2 == 0 or not alternate_seats:
            deal_seed = deal_rng.randrange(2**31)
        state = new_deal(seed=deal_seed)
        swapped = alternate_seats and hand_index % 2 == 1
        team0_agent, team1_agent = (second_agent, first_agent) if swapped else (first_agent, second_agent)

        while not is_terminal(state):
            player = state.current_player
            agent = team0_agent if team_of(player) == 0 else team1_agent
            action = agent(state, player)
            state, _info = engine_step(state, action)

        breakdown = score_hand(state)
        diff = breakdown.points[0] - breakdown.points[1]
        if swapped:
            diff = -diff
        score_diffs.append(diff)
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        else:
            ties += 1

    return EvalResult(
        num_hands=num_hands,
        wins=wins,
        losses=losses,
        ties=ties,
        avg_score_diff=float(np.mean(score_diffs)),
    )


def play_evaluation(
    net: ActorCriticNet, num_hands: int = 200, seed: int | None = None, device: torch.device | str = "cpu",
) -> EvalResult:
    """Rete (greedy) vs agente random, sedili alternati mano per mano."""
    rng = random.Random(seed)
    return play_match(greedy_agent(net, device), random_agent(rng), num_hands=num_hands, seed=seed)


def play_vs_heuristic(
    net: ActorCriticNet, num_hands: int = 200, seed: int | None = None, device: torch.device | str = "cpu",
) -> EvalResult:
    """Rete (greedy) vs bot euristico di buon senso, sedili alternati -
    un metro molto piu' severo del random."""
    return play_match(greedy_agent(net, device), heuristic_agent(), num_hands=num_hands, seed=seed)


def play_checkpoint_match(
    net_a: ActorCriticNet, net_b: ActorCriticNet, num_hands: int = 200, seed: int | None = None,
    device: torch.device | str = "cpu",
) -> EvalResult:
    """net_a (greedy) vs net_b (greedy), sedili alternati - per confrontare
    due checkpoint (es. rete piu' allenata vs rete meno allenata); win_rate
    e score_diff sono dal punto di vista di net_a."""
    return play_match(greedy_agent(net_a, device), greedy_agent(net_b, device), num_hands=num_hands, seed=seed)


def main(argv=None) -> None:
    """CLI: valuta un checkpoint (greedy) contro un avversario su N mani,
    sedili alternati mano per mano.

    Uso:
      python -m scopone.rl.evaluate checkpoints_pool/net_iter125.pt --opponent heuristic --hands 300
      python -m scopone.rl.evaluate checkpoints_pool/net_iter125.pt --opponent random --hands 300
      python -m scopone.rl.evaluate checkpoints_pool/net_iter125.pt --opponent checkpoints_pool/net_iter25.pt
      python -m scopone.rl.evaluate checkpoints_a/net_iter300.pt --search-worlds 20 --hands 100
    """
    import argparse

    parser = argparse.ArgumentParser(description="Valuta un checkpoint contro un avversario")
    parser.add_argument("checkpoint", help="percorso del checkpoint .pt da valutare")
    parser.add_argument(
        "--opponent", default="heuristic",
        help="'random', 'heuristic' (default), oppure percorso di un altro checkpoint .pt",
    )
    parser.add_argument("--hands", type=int, default=300)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--search-worlds", type=int, default=0,
        help="se > 0, il checkpoint valutato gioca con la ricerca PIMC su questo numero "
             "di determinizzazioni per mossa invece che con la policy greedy",
    )
    parser.add_argument(
        "--search-mode", choices=("rollout", "value"), default="rollout",
        help="valutatore dei mondi PIMC: 'rollout' (forte, lento) o 'value' (critico, veloce)",
    )
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    net = load_checkpoint(args.checkpoint, device=device)

    if args.opponent == "random":
        opponent_agent = random_agent(random.Random(args.seed))
    elif args.opponent == "heuristic":
        opponent_agent = heuristic_agent()
    else:
        opponent_net = load_checkpoint(args.opponent, device=device)
        opponent_agent = greedy_agent(opponent_net, device)

    if args.search_worlds > 0:
        from .pimc import pimc_agent  # import pigro: pimc dipende da questo modulo

        agent = pimc_agent(
            net, num_worlds=args.search_worlds, mode=args.search_mode,
            device=device, rng=random.Random(args.seed),
        )
    else:
        agent = greedy_agent(net, device)

    result = play_match(agent, opponent_agent, num_hands=args.hands, seed=args.seed)
    print(f"{args.checkpoint} vs {args.opponent}: {result.summary()}")


if __name__ == "__main__":
    main()
