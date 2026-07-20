"""Loop di training self-play + PPO con due reti che si allenano l'una
contro l'altra dal vivo, tipicamente una per GPU, invece che ciascuna solo
contro se stessa.

Un solo processo Python basta per usare due GPU: le feature sono numpy e la
conversione a tensore avviene per-chiamata con un device esplicito (cfr.
`selfplay.py`), quindi non serve multiprocessing - `net_a` vive su
`--device-a`, `net_b` su `--device-b`, ed entrambe restano semplicemente
tensori PyTorch su device diversi nello stesso processo.

Mitigazione anti co-adattamento: se le due reti giocassero SOLO l'una contro
l'altra rischierebbero di convergere su una coppia di strategie strette,
forti solo l'una contro l'altra (lo stesso rischio, per una coppia di reti,
del "inseguirsi la coda" gia' osservato in `train.py` per il self-play
contro l'ultima versione di se stessi). Percio', indipendentemente per
ciascuna squadra, una frazione delle mani (`--pool-opponent-prob`,
`--heuristic-opponent-prob`) usa invece un checkpoint congelato dal proprio
pool storico o il bot euristico (cfr. `selfplay.play_one_hand_dual`).

Uso:
  python -m scopone.rl.train_dual --iterations 500 \
      --device-a cuda:0 --device-b cuda:1 \
      --checkpoint-dir-a checkpoints_a --checkpoint-dir-b checkpoints_b
"""

from __future__ import annotations

import argparse
import copy
import os
import random

import torch

from .evaluate import greedy_agent, play_checkpoint_match, play_evaluation, play_match, play_vs_heuristic
from .network import ActorCriticNet
from .parallel_selfplay import ParallelDualSelfplay
from .ppo import ppo_update
from .returns import normalize_advantages, to_training_samples
from .selfplay import generate_selfplay_batch_dual


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training self-play PPO: due reti che si allenano l'una contro l'altra",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--hands-per-batch", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-hands", type=int, default=200)
    parser.add_argument("--checkpoint-dir-a", type=str, default="checkpoints_a")
    parser.add_argument("--checkpoint-dir-b", type=str, default="checkpoints_b")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.02)
    parser.add_argument(
        "--entropy-coef-final", type=float, default=0.002,
        help="valore di entropy_coef all'ultima iterazione, interpolato linearmente da --entropy-coef",
    )
    parser.add_argument(
        "--belief-coef", type=float, default=0.25,
        help="peso della loss ausiliaria di belief (predizione delle mani nascoste, "
             "etichette gratis dal full state; 0 = disattivata)",
    )
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--device-a", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--device-b", type=str,
        default="cuda:1" if torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu"),
    )
    parser.add_argument(
        "--pool-opponent-prob", type=float, default=0.4,
        help="probabilita', indipendente per ciascuna squadra, che quella squadra usi un "
             "checkpoint congelato dal proprio pool invece di giocare dal vivo contro l'altra rete",
    )
    parser.add_argument(
        "--pool-max-size", type=int, default=10,
        help="numero massimo di checkpoint storici tenuti in ciascun pool (i piu' vecchi vengono scartati)",
    )
    parser.add_argument(
        "--heuristic-opponent-prob", type=float, default=0.4,
        help="probabilita', indipendente per ciascuna squadra, che quella squadra usi il bot "
             "euristico invece di giocare dal vivo contro l'altra rete",
    )
    parser.add_argument(
        "--gae-lambda", type=float, default=0.95,
        help="lambda di GAE per il calcolo dei vantaggi (1.0 = ritorno Montecarlo puro, "
             "il comportamento delle prime run)",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=256,
        help="larghezza dei torso attore/critico (le prime run usavano 128 a 2 strati; "
             "ora il default e' 256 a 3 strati)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=24,
        help="processi CPU paralleli per la generazione del self-play (0 = sequenziale "
             "nel processo principale, come le prime run)",
    )
    return parser.parse_args(argv)


def _frozen_copy(net: ActorCriticNet) -> ActorCriticNet:
    frozen = copy.deepcopy(net)
    frozen.eval()
    for param in frozen.parameters():
        param.requires_grad_(False)
    return frozen


def _run_eval_block(
    label: str, net: ActorCriticNet, device: torch.device,
    previous_checkpoint: ActorCriticNet | None, eval_hands: int, base_seed: int,
) -> None:
    eval_result = play_evaluation(net, num_hands=eval_hands, seed=base_seed, device=device)
    print(
        f"  [{label}] vs random: win_rate={eval_result.win_rate:.1%} "
        f"avg_score_diff={eval_result.avg_score_diff:+.2f} "
        f"(W{eval_result.wins}/L{eval_result.losses}/T{eval_result.ties})",
        flush=True,
    )
    vs_heuristic = play_vs_heuristic(net, num_hands=eval_hands, seed=base_seed + 1, device=device)
    print(
        f"  [{label}] vs euristico: win_rate={vs_heuristic.win_rate:.1%} "
        f"avg_score_diff={vs_heuristic.avg_score_diff:+.2f} "
        f"(W{vs_heuristic.wins}/L{vs_heuristic.losses}/T{vs_heuristic.ties})",
        flush=True,
    )
    if previous_checkpoint is not None:
        vs_prev = play_checkpoint_match(
            net, previous_checkpoint, num_hands=eval_hands, seed=base_seed + 2, device=device,
        )
        print(
            f"  [{label}] vs se stesso precedente: win_rate={vs_prev.win_rate:.1%} "
            f"avg_score_diff={vs_prev.avg_score_diff:+.2f} "
            f"(W{vs_prev.wins}/L{vs_prev.losses}/T{vs_prev.ties})",
            flush=True,
        )


def train(args: argparse.Namespace) -> tuple[ActorCriticNet, ActorCriticNet]:
    device_a = torch.device(args.device_a)
    device_b = torch.device(args.device_b)
    print(f"Device A: {device_a}  Device B: {device_b}")

    arch = dict(hidden_dim=args.hidden_dim)
    net_a = ActorCriticNet(**arch).to(device_a)
    net_b = ActorCriticNet(**arch).to(device_b)
    optimizer_a = torch.optim.Adam(net_a.parameters(), lr=args.lr)
    optimizer_b = torch.optim.Adam(net_b.parameters(), lr=args.lr)
    seed_rng = random.Random(args.seed)

    os.makedirs(args.checkpoint_dir_a, exist_ok=True)
    os.makedirs(args.checkpoint_dir_b, exist_ok=True)

    workers = ParallelDualSelfplay(args.num_workers, arch) if args.num_workers > 0 else None
    if workers is not None:
        print(f"Self-play parallelo su {args.num_workers} worker CPU")

    # In modalita' parallela i pool sono liste di CHIAVI registrate nei
    # worker (gli state_dict vivono in `workers`); in modalita' sequenziale
    # sono liste di reti congelate, come nelle prime run.
    pool_a: list = []
    pool_b: list = []

    try:
        _train_loop(args, net_a, net_b, optimizer_a, optimizer_b, device_a, device_b,
                    seed_rng, workers, pool_a, pool_b)
    finally:
        if workers is not None:
            workers.close()
    return net_a, net_b


def _train_loop(args, net_a, net_b, optimizer_a, optimizer_b, device_a, device_b,
                seed_rng, workers, pool_a, pool_b) -> None:
    previous_a: ActorCriticNet | None = None
    previous_b: ActorCriticNet | None = None

    for iteration in range(1, args.iterations + 1):
        batch_seed = seed_rng.randrange(2**31)

        # Decay lineare dell'entropia, condiviso dalle due reti (stessa
        # logica di train.py): esplorazione piena a inizio training, policy
        # piu' affilata verso la fine.
        progress = (iteration - 1) / max(args.iterations - 1, 1)
        entropy_coef = args.entropy_coef + (args.entropy_coef_final - args.entropy_coef) * progress

        if workers is not None:
            trajectories_a, trajectories_b = workers.generate(
                net_a, net_b, args.hands_per_batch, seed=batch_seed,
                pool_keys_a=pool_a, pool_keys_b=pool_b,
                pool_opponent_prob=args.pool_opponent_prob,
                heuristic_opponent_prob=args.heuristic_opponent_prob,
            )
        else:
            trajectories_a, trajectories_b = generate_selfplay_batch_dual(
                net_a, net_b, args.hands_per_batch, seed=batch_seed,
                device_a=device_a, device_b=device_b,
                pool_a=pool_a, pool_b=pool_b,
                pool_opponent_prob=args.pool_opponent_prob,
                heuristic_opponent_prob=args.heuristic_opponent_prob,
            )

        samples_a = to_training_samples(trajectories_a, gamma=args.gamma, gae_lambda=args.gae_lambda)
        samples_b = to_training_samples(trajectories_b, gamma=args.gamma, gae_lambda=args.gae_lambda)
        normalize_advantages(samples_a)
        normalize_advantages(samples_b)

        stats_a = ppo_update(
            net_a, optimizer_a, samples_a,
            clip_eps=args.clip_eps, value_coef=args.value_coef,
            entropy_coef=entropy_coef, belief_coef=args.belief_coef, epochs=args.ppo_epochs, device=device_a,
        )
        stats_b = ppo_update(
            net_b, optimizer_b, samples_b,
            clip_eps=args.clip_eps, value_coef=args.value_coef,
            entropy_coef=entropy_coef, belief_coef=args.belief_coef, epochs=args.ppo_epochs, device=device_b,
        )

        print(
            f"[{iteration}/{args.iterations}] entropy_coef={entropy_coef:.4f} "
            f"A: policy_loss={stats_a['policy_loss']:.4f} value_loss={stats_a['value_loss']:.4f} "
            f"belief_loss={stats_a['belief_loss']:.4f} "
            f"entropy={stats_a['entropy']:.4f} pool_size={len(pool_a)} | "
            f"B: policy_loss={stats_b['policy_loss']:.4f} value_loss={stats_b['value_loss']:.4f} "
            f"belief_loss={stats_b['belief_loss']:.4f} "
            f"entropy={stats_b['entropy']:.4f} pool_size={len(pool_b)}",
            flush=True,
        )

        is_last = iteration == args.iterations
        if iteration % args.eval_every == 0 or is_last:
            _run_eval_block("A", net_a, device_a, previous_a, args.eval_hands, batch_seed + 10)
            _run_eval_block("B", net_b, device_b, previous_b, args.eval_hands, batch_seed + 20)

            # Il confronto che conta per questa modalita': A contro B dal
            # vivo. Le due reti restano ciascuna sul proprio device - a
            # differenza di `play_checkpoint_match` (un solo `device`
            # condiviso, presuppone reti colocate), qui si costruiscono i
            # due agenti greedy con il device proprio di ciascuna rete.
            a_vs_b = play_match(
                greedy_agent(net_a, device_a), greedy_agent(net_b, device_b),
                num_hands=args.eval_hands, seed=batch_seed + 30,
            )
            print(
                f"  A vs B: win_rate(A)={a_vs_b.win_rate:.1%} "
                f"avg_score_diff={a_vs_b.avg_score_diff:+.2f} "
                f"(W{a_vs_b.wins}/L{a_vs_b.losses}/T{a_vs_b.ties})",
                flush=True,
            )

            checkpoint_path_a = os.path.join(args.checkpoint_dir_a, f"net_iter{iteration}.pt")
            checkpoint_path_b = os.path.join(args.checkpoint_dir_b, f"net_iter{iteration}.pt")
            torch.save(net_a.state_dict(), checkpoint_path_a)
            torch.save(net_b.state_dict(), checkpoint_path_b)
            print(f"  checkpoint salvati: {checkpoint_path_a}, {checkpoint_path_b}", flush=True)

            previous_a = _frozen_copy(net_a)
            previous_b = _frozen_copy(net_b)
            if workers is not None:
                pool_a.append(workers.register_pool_checkpoint(net_a))
                pool_b.append(workers.register_pool_checkpoint(net_b))
            else:
                pool_a.append(_frozen_copy(net_a))
                pool_b.append(_frozen_copy(net_b))
            if len(pool_a) > args.pool_max_size:
                pool_a.pop(0)
            if len(pool_b) > args.pool_max_size:
                pool_b.pop(0)
            if workers is not None:
                workers.prune_pool(set(pool_a) | set(pool_b))


def main(argv=None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
