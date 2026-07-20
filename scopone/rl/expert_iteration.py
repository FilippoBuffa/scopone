"""Expert iteration (Tier 3): la ricerca PIMC fa da insegnante alla rete.

E' il cuore dello schema AlphaZero adattato all'informazione imperfetta
(cfr. ExIt di Anthony et al. e AlphaZe**): ad ogni round
1. l'agente PIMC costruito sulla rete corrente gioca un batch di mani
   (tutti e 4 i posti), registrando ogni decisione: la ricerca e' un
   OPERATORE DI MIGLIORAMENTO della policy - le sue scelte sono
   (tendenzialmente) migliori di quelle della policy nuda;
2. l'attore viene distillato verso le scelte della ricerca (cross-entropy
   sulle azioni legali) e il critico verso gli esiti reali delle mani
   (MSE sul residuo di potenziale, la stessa semantica del training PPO -
   cfr. `pimc.py` per il perche' del residuo);
3. la rete migliorata rende migliore la ricerca del round successivo.

Nota di onesta': il guadagno per round dipende da quanto la ricerca batte
davvero la policy nuda, che a sua volta dipende dalla qualita' del critico
(modalita' 'value') o dal budget di rollout. Con un critico debole il
maestro e' appena sopra l'allievo e il progresso e' lento; il prior della
policy in `pimc_agent` garantisce comunque che il maestro non sia PEGGIORE
dell'allievo.

Uso:
  python -m scopone.rl.expert_iteration --init checkpoints_a/net_iter500.pt \
      --rounds 10 --hands-per-round 512 --worlds 32 --out-dir checkpoints_exit
"""

from __future__ import annotations

import argparse
import copy
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import multiprocessing as mp

import numpy as np
import torch

from ..engine import is_terminal, legal_actions, new_deal, observation
from ..rules import apply_action
from ..scoring import score_hand
from ..state import GameState, team_of
from .evaluate import (
    greedy_agent,
    heuristic_agent,
    load_checkpoint,
    play_match,
    play_vs_heuristic,
)
from .features import encode_action, encode_full_state, encode_observation, unseen_by_rank
from .network import ActorCriticNet
from .pimc import pimc_scores


@dataclass
class Decision:
    state_feat: np.ndarray
    action_feats: np.ndarray   # (N, ACTION_DIM) delle azioni legali
    chosen_index: int          # scelta dell'esperto PIMC (argmax dei punteggi)
    policy_target: np.ndarray  # (N,) distribuzione soft dai punteggi di ricerca
    full_state_feat: np.ndarray
    value_target: float        # residuo di potenziale realizzato, scala del critico


def _potential_for(state: GameState, team: int) -> float:
    breakdown = score_hand(state)
    return float(breakdown.points[team] - breakdown.points[1 - team])


def _play_expert_hand(net: ActorCriticNet, seed: int, worlds: int, mode: str,
                      prior_weight: float, rng: random.Random,
                      temperature: float = 1.0) -> list[Decision]:
    """Gioca una mano con l'esperto PIMC su tutti e 4 i posti. Il target di
    policy per la distillazione e' la distribuzione SOFT dei punteggi di
    ricerca (softmax a temperatura `temperature`, in punti-partita), non
    l'argmax: con pochi mondi l'argmax dell'esperto contiene rumore di
    campionamento, e distillare sull'argmax insegna anche quello. La
    distribuzione soft comunica pure QUANTO un'azione domina le altre."""
    state = new_deal(seed=seed)
    pending: list[tuple[Decision, int, float]] = []  # (decisione, team, potenziale al momento)

    while not is_terminal(state):
        player = state.current_player
        team = team_of(player)
        actions, scores = pimc_scores(
            net, state, player, num_worlds=worlds, mode=mode, rng=rng,
            prior_weight=prior_weight,
        )
        chosen_index = int(np.argmax(scores))
        action = actions[chosen_index]

        if len(actions) > 1:
            shifted = (scores - scores.max()) / max(temperature, 1e-6)
            policy_target = np.exp(shifted)
            policy_target = (policy_target / policy_target.sum()).astype(np.float32)

            obs = observation(state, player)
            known = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
            danger = unseen_by_rank(known)
            decision = Decision(
                state_feat=encode_observation(obs),
                action_feats=np.stack(
                    [encode_action(a, danger, obs.table) for a in actions]
                ).astype(np.float32),
                chosen_index=chosen_index,
                policy_target=policy_target,
                full_state_feat=encode_full_state(state, player),
                value_target=0.0,  # riempito a fine mano
            )
            pending.append((decision, team, _potential_for(state, team)))

        state, _is_scopa = apply_action(state, action)

    decisions = []
    for decision, team, potential in pending:
        final_diff = _potential_for(state, team)
        decision.value_target = (final_diff - potential) / 4.0
        decisions.append(decision)
    return decisions


def _worker_collect(payload) -> list[Decision]:
    torch.set_num_threads(1)
    state_dict, arch, num_hands, seed, worlds, mode, prior_weight, temperature = payload
    net = ActorCriticNet(**arch)
    net.load_state_dict(state_dict)
    net.eval()
    rng = random.Random(seed)
    decisions: list[Decision] = []
    for _ in range(num_hands):
        decisions.extend(_play_expert_hand(
            net, seed=rng.randrange(2**31), worlds=worlds, mode=mode,
            prior_weight=prior_weight, rng=rng, temperature=temperature,
        ))
    return decisions


def collect_decisions(
    net: ActorCriticNet, arch: dict, num_hands: int, seed: int | None,
    worlds: int, mode: str, prior_weight: float, temperature: float,
    executor: ProcessPoolExecutor | None,
) -> list[Decision]:
    state_dict = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    if executor is None:
        return _worker_collect(
            (state_dict, arch, num_hands, seed, worlds, mode, prior_weight, temperature))

    num_workers = executor._max_workers
    base, extra = divmod(num_hands, num_workers)
    seed_rng = random.Random(seed)
    payloads = [
        (state_dict, arch, base + (1 if i < extra else 0), seed_rng.randrange(2**31),
         worlds, mode, prior_weight, temperature)
        for i in range(num_workers)
    ]
    decisions: list[Decision] = []
    for chunk in executor.map(_worker_collect, payloads):
        decisions.extend(chunk)
    return decisions


def distill(
    net: ActorCriticNet, optimizer: torch.optim.Optimizer, decisions: list[Decision],
    *, value_coef: float = 0.5, belief_coef: float = 0.0, epochs: int = 2,
    batch_size: int = 1024, device: torch.device | str = "cpu",
) -> dict:
    """Cross-entropy dell'attore verso la DISTRIBUZIONE soft dell'esperto
    (non l'argmax: distillare l'argmax di un esperto a pochi mondi insegna
    anche il suo rumore di campionamento) + MSE del critico verso gli esiti
    reali. Stesso batching a lunghezza variabile di `ppo.ppo_update`
    (repeat_interleave + split sui conteggi azioni)."""
    device = torch.device(device)
    stats = {"policy_loss": 0.0, "value_loss": 0.0}
    if not decisions:
        return stats

    for _ in range(epochs):
        order = np.random.permutation(len(decisions))
        for start in range(0, len(order), batch_size):
            batch = [decisions[i] for i in order[start:start + batch_size]]

            state_feats = torch.tensor(
                np.stack([d.state_feat for d in batch]), dtype=torch.float32, device=device)
            full_state_feats = torch.tensor(
                np.stack([d.full_state_feat for d in batch]), dtype=torch.float32, device=device)
            action_counts = [d.action_feats.shape[0] for d in batch]
            counts_tensor = torch.tensor(action_counts, device=device)
            all_action_feats = torch.tensor(
                np.concatenate([d.action_feats for d in batch], axis=0),
                dtype=torch.float32, device=device)
            flat_targets = torch.tensor(
                np.concatenate([d.policy_target for d in batch]),
                dtype=torch.float32, device=device)
            value_targets = torch.tensor(
                [d.value_target for d in batch], dtype=torch.float32, device=device)

            optimizer.zero_grad()

            state_embeds = net.torso(state_feats)
            repeated = state_embeds.repeat_interleave(counts_tensor, dim=0)
            action_embeds = net.action_encoder(all_action_feats)
            flat_logits = net.scorer(torch.cat([repeated, action_embeds], dim=-1)).squeeze(-1)

            cross_entropies = []
            for logits, target in zip(
                torch.split(flat_logits, action_counts),
                torch.split(flat_targets, action_counts),
            ):
                cross_entropies.append(-(target * torch.log_softmax(logits, dim=-1)).sum())
            policy_loss = torch.stack(cross_entropies).mean()

            values = net.value_head(net.critic_torso(full_state_feats)).squeeze(-1)
            value_loss = ((values - value_targets) ** 2).mean()

            belief_loss = torch.zeros((), device=device)
            if belief_coef > 0.0:
                from ..cards import NUM_CARDS
                from .ppo import belief_labels_from_full_state

                belief_logits = net.belief_head(state_embeds).view(-1, NUM_CARDS, 3)
                labels = belief_labels_from_full_state(full_state_feats)
                belief_loss = torch.nn.functional.cross_entropy(
                    belief_logits.reshape(-1, 3), labels.reshape(-1), ignore_index=-100,
                )

            loss = policy_loss + value_coef * value_loss + belief_coef * belief_loss
            loss.backward()
            optimizer.step()

            stats = {"policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item())}

    return stats


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expert iteration: PIMC insegnante della rete")
    parser.add_argument("--init", type=str, default=None,
                        help="checkpoint di partenza (default: rete nuova)")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--hands-per-round", type=int, default=512)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--mode", choices=("rollout", "value"), default="value",
                        help="valutatore PIMC per la raccolta dati ('value' e' ~100x piu' veloce)")
    parser.add_argument("--prior-weight", type=float, default=2.0)
    parser.add_argument(
        "--distill-temperature", type=float, default=1.0,
        help="temperatura (in punti-partita) del softmax sui punteggi di ricerca che "
             "produce i target soft di distillazione",
    )
    parser.add_argument(
        "--gate-hands", type=int, default=200,
        help="gating stile AlphaZero: la rete di fine round sostituisce la migliore solo "
             "se non perde contro di lei su questo numero di mani (0 = gating disattivato)",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument(
        "--belief-coef", type=float, default=0.25,
        help="peso della loss ausiliaria di belief anche in distillazione (0 = spenta)",
    )
    parser.add_argument("--num-workers", type=int, default=24)
    parser.add_argument("--eval-hands", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default="checkpoints_exit")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def train(args: argparse.Namespace) -> ActorCriticNet:
    device = torch.device(args.device)
    if args.init:
        net = load_checkpoint(args.init, device=device)
        from .evaluate import _infer_architecture
        arch = _infer_architecture(torch.load(args.init, map_location="cpu"))
    else:
        net = ActorCriticNet().to(device)
        arch = {}
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    seed_rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    executor = None
    if args.num_workers > 0:
        executor = ProcessPoolExecutor(
            max_workers=args.num_workers, mp_context=mp.get_context("spawn"),
        )

    # Gating stile AlphaZero: `best` e' l'ultima rete ACCETTATA; genera i
    # dati del round e fa da pietra di paragone. Un round che peggiora la
    # rete (succede: la distillazione puo' degradare silenziosamente) viene
    # scartato e si riparte dai pesi di `best`.
    best = copy.deepcopy(net)
    best.eval()
    try:
        for round_index in range(1, args.rounds + 1):
            round_seed = seed_rng.randrange(2**31)

            decisions = collect_decisions(
                best, arch, args.hands_per_round, round_seed,
                args.worlds, args.mode, args.prior_weight,
                args.distill_temperature, executor,
            )
            net.load_state_dict(best.state_dict())
            net.train()
            stats = distill(
                net, optimizer, decisions,
                value_coef=args.value_coef, belief_coef=args.belief_coef,
                epochs=args.epochs, device=device,
            )
            print(
                f"[round {round_index}/{args.rounds}] decisioni={len(decisions)} "
                f"policy_loss={stats['policy_loss']:.4f} value_loss={stats['value_loss']:.4f}",
                flush=True,
            )

            net.eval()
            vs_heur = play_vs_heuristic(net, num_hands=args.eval_hands,
                                        seed=round_seed + 1, device=device)
            print(f"  greedy vs euristico: {vs_heur.summary()}", flush=True)

            accepted = True
            if args.gate_hands > 0:
                gate = play_match(
                    greedy_agent(net, device), greedy_agent(best, device),
                    num_hands=args.gate_hands, seed=round_seed + 2,
                )
                accepted = gate.avg_score_diff >= 0.0
                verdict = "ACCETTATA" if accepted else "SCARTATA"
                print(f"  gate vs migliore: {gate.summary()} -> {verdict}", flush=True)

            if accepted:
                best = copy.deepcopy(net)
                best.eval()
                checkpoint_path = os.path.join(args.out_dir, f"net_round{round_index}.pt")
                torch.save(best.state_dict(), checkpoint_path)
                print(f"  checkpoint salvato: {checkpoint_path}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown()

    net.load_state_dict(best.state_dict())
    net.eval()
    return net


def main(argv=None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
