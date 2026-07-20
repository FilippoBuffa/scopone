"""Loop di training self-play + PPO, con pool di avversari storici.

Uso:
  python -m scopone.rl.train --iterations 200 --hands-per-batch 64 \
      --eval-every 20 --eval-hands 200 --checkpoint-dir checkpoints

Pool di avversari storici: ad ogni checkpoint salvato, una copia congelata
della rete corrente entra in un pool; per una frazione delle mani di
self-play (`--pool-opponent-prob`) una squadra gioca con un checkpoint
campionato dal pool invece che con la rete in allenamento. Questo evita che
la rete si alleni sempre e solo contro l'ultima versione di se stessa
(vedi `selfplay.py` per i dettagli e la motivazione empirica).

Bot euristico in self-play: indipendentemente dal pool, per un'altra
frazione di mani (`--heuristic-opponent-prob`) l'avversario e' il bot
euristico di buon senso - pressione punitiva costante e deterministica su
errori "ovvi" che il pool (fatto di reti anch'esse in training) non
garantisce di punire sempre.

L'entropy_coef decade linearmente da `--entropy-coef` a
`--entropy-coef-final` nel corso del training: esplorazione piena a inizio
run, policy piu' affilata verso la fine.

Ad ogni valutazione periodica, oltre al confronto con un agente random,
viene anche eseguito un confronto diretto col checkpoint precedente e uno
col bot euristico: quest'ultimo e' la metrica che conta davvero per la
classe di errori discussa (battere il random e' un traguardo basso).
"""

from __future__ import annotations

import argparse
import copy
import os
import random

import torch

from .evaluate import play_checkpoint_match, play_evaluation, play_vs_heuristic
from .network import ActorCriticNet
from .ppo import ppo_update
from .returns import normalize_advantages, to_training_samples
from .selfplay import generate_selfplay_batch


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training self-play PPO per lo Scopone")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hands-per-batch", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-hands", type=int, default=200)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument(
        "--gae-lambda", type=float, default=0.95,
        help="lambda di GAE per il calcolo dei vantaggi (1.0 = ritorno Montecarlo puro)",
    )
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument(
        "--entropy-coef-final", type=float, default=0.002,
        help="valore di entropy_coef all'ultima iterazione: interpolato linearmente da "
             "--entropy-coef, cosi' l'esplorazione si riduce verso fine training invece di "
             "restare costante",
    )
    parser.add_argument(
        "--belief-coef", type=float, default=0.25,
        help="peso della loss ausiliaria di belief (predizione delle mani nascoste, "
             "etichette gratis dal full state; 0 = disattivata)",
    )
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
        help="'cuda' o 'cpu' (default: cuda se disponibile)",
    )
    parser.add_argument(
        "--pool-opponent-prob", type=float, default=0.3,
        help="probabilita' che una mano usi un avversario congelato dal pool invece della rete corrente",
    )
    parser.add_argument(
        "--pool-max-size", type=int, default=10,
        help="numero massimo di checkpoint storici tenuti nel pool (i piu' vecchi vengono scartati)",
    )
    parser.add_argument(
        "--heuristic-opponent-prob", type=float, default=0.25,
        help="probabilita' che una mano usi il bot euristico (invece del pool o della rete "
             "corrente) come avversario - pressione punitiva costante sugli errori 'ovvi' "
             "che il pool non garantisce di punire sempre",
    )
    parser.add_argument(
        "--exploit", type=str, default=None,
        help="modalita' exploiter: percorso di un checkpoint CONGELATO che fara' da "
             "avversario in OGNI mano (ignora pool ed euristico). Misura worst-case: se "
             "una rete fresca allenata cosi' demolisce il bersaglio, la sua policy e' "
             "fragile e i suoi win rate medi sono cosmetici",
    )
    return parser.parse_args(argv)


def _frozen_copy(net: ActorCriticNet) -> ActorCriticNet:
    frozen = copy.deepcopy(net)
    frozen.eval()
    for param in frozen.parameters():
        param.requires_grad_(False)
    return frozen


def train(args: argparse.Namespace) -> ActorCriticNet:
    device = torch.device(args.device)
    print(f"Device: {device}")

    net = ActorCriticNet().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    seed_rng = random.Random(args.seed)

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    exploit_target = None
    exploit_agent = None
    if args.exploit:
        from .evaluate import greedy_agent, load_checkpoint

        exploit_target = load_checkpoint(args.exploit, device=device)
        exploit_agent = greedy_agent(exploit_target, device)
        print(f"Modalita' exploiter: bersaglio congelato {args.exploit}", flush=True)

    pool: list[ActorCriticNet] = []
    previous_checkpoint: ActorCriticNet | None = None

    for iteration in range(1, args.iterations + 1):
        batch_seed = seed_rng.randrange(2**31)

        # Decay lineare: esplorazione piena a inizio training, policy piu'
        # affilata verso la fine (invece di un entropy_coef costante per
        # tutta la durata del run).
        progress = (iteration - 1) / max(args.iterations - 1, 1)
        entropy_coef = args.entropy_coef + (args.entropy_coef_final - args.entropy_coef) * progress

        trajectories = generate_selfplay_batch(
            net, args.hands_per_batch, seed=batch_seed, device=device,
            opponent_pool=pool, pool_opponent_prob=args.pool_opponent_prob,
            heuristic_opponent_prob=args.heuristic_opponent_prob,
            fixed_opponent_agent=exploit_agent,
        )
        samples = to_training_samples(trajectories, gamma=args.gamma, gae_lambda=args.gae_lambda)
        normalize_advantages(samples)
        stats = ppo_update(
            net, optimizer, samples,
            clip_eps=args.clip_eps, value_coef=args.value_coef,
            entropy_coef=entropy_coef, belief_coef=args.belief_coef, epochs=args.ppo_epochs, device=device,
        )

        print(
            f"[{iteration}/{args.iterations}] "
            f"policy_loss={stats['policy_loss']:.4f} "
            f"value_loss={stats['value_loss']:.4f} "
            f"belief_loss={stats['belief_loss']:.4f} "
            f"entropy={stats['entropy']:.4f} "
            f"entropy_coef={entropy_coef:.4f} "
            f"pool_size={len(pool)}",
            flush=True,
        )

        is_last = iteration == args.iterations
        if iteration % args.eval_every == 0 or is_last:
            eval_result = play_evaluation(net, num_hands=args.eval_hands, seed=batch_seed + 1, device=device)
            print(
                f"  eval vs random: win_rate={eval_result.win_rate:.1%} "
                f"avg_score_diff={eval_result.avg_score_diff:+.2f} "
                f"(W{eval_result.wins}/L{eval_result.losses}/T{eval_result.ties})",
                flush=True,
            )

            if previous_checkpoint is not None:
                vs_prev = play_checkpoint_match(
                    net, previous_checkpoint, num_hands=args.eval_hands, seed=batch_seed + 2, device=device,
                )
                print(
                    f"  vs checkpoint precedente: win_rate={vs_prev.win_rate:.1%} "
                    f"avg_score_diff={vs_prev.avg_score_diff:+.2f} "
                    f"(W{vs_prev.wins}/L{vs_prev.losses}/T{vs_prev.ties})",
                    flush=True,
                )

            # Metro piu' severo del random: cattura proprio la classe di
            # errori discussa (scarti pericolosi su tavolo vuoto) che l'eval
            # vs random non fa emergere.
            vs_heuristic = play_vs_heuristic(net, num_hands=args.eval_hands, seed=batch_seed + 3, device=device)
            print(
                f"  vs euristico: win_rate={vs_heuristic.win_rate:.1%} "
                f"avg_score_diff={vs_heuristic.avg_score_diff:+.2f} "
                f"(W{vs_heuristic.wins}/L{vs_heuristic.losses}/T{vs_heuristic.ties})",
                flush=True,
            )

            if exploit_target is not None:
                # La metrica della modalita' exploiter: quanto l'exploiter
                # sta gia' demolendo il bersaglio congelato.
                vs_target = play_checkpoint_match(
                    net, exploit_target, num_hands=args.eval_hands, seed=batch_seed + 4, device=device,
                )
                print(f"  exploiter vs bersaglio: {vs_target.summary()}", flush=True)

            checkpoint_path = os.path.join(args.checkpoint_dir, f"net_iter{iteration}.pt")
            torch.save(net.state_dict(), checkpoint_path)
            print(f"  checkpoint salvato: {checkpoint_path}", flush=True)

            previous_checkpoint = _frozen_copy(net)
            pool.append(_frozen_copy(net))
            if len(pool) > args.pool_max_size:
                pool.pop(0)

    return net


def main(argv=None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
