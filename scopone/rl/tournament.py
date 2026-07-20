"""Torneo round-robin tra agenti eterogenei, con intervalli di confidenza.

Il sistema di misura prescritto da docs/APPROCCIO.md §5.2, in un comando:
ogni coppia di agenti gioca `--hands` mani (coppie duplicate a sedili
invertiti, via `play_match`), e ogni cella riporta win rate con CI95 di
Wilson. Serve a non trarre mai piu' conclusioni da 60 mani contro un
avversario solo.

Specifiche agente (ripetibili in --agents):
  random                       agente casuale
  heuristic                    bot euristico
  ismcts[:ITER]                SO-ISMCTS senza rete (default 1000 iterazioni)
  greedy:PATH                  policy greedy di un checkpoint
  pimc:PATH[:MONDI[:MODE]]     ricerca PIMC sopra un checkpoint
  pimc-infer:PATH[:MONDI[:MODE]]  come pimc, con inferenza sui mondi
                               (verosimiglianza dello storico sotto la policy)
  pimc-belief:PATH[:MONDI[:MODE]] come pimc, con mondi campionati dalla
                               testa di belief (solo reti allenate con
                               --belief-coef > 0)

Esempio:
  python -m scopone.rl.tournament --hands 400 --agents \\
      heuristic ismcts:2000 greedy:checkpoints_a/net_iter1000.pt \\
      pimc:checkpoints_a/net_iter1000.pt:32:rollout \\
      pimc-infer:checkpoints_a/net_iter1000.pt:32:rollout
"""

from __future__ import annotations

import argparse
import random

from .evaluate import (
    Agent,
    greedy_agent,
    heuristic_agent,
    load_checkpoint,
    play_match,
    random_agent,
)


def build_agent(spec: str, seed: int | None) -> tuple[str, Agent]:
    rng = random.Random(seed)
    if spec == "random":
        return spec, random_agent(rng)
    if spec == "heuristic":
        return spec, heuristic_agent()
    if spec == "ismcts" or spec.startswith("ismcts:"):
        from .ismcts import ismcts_agent

        parts = spec.split(":")
        iterations = int(parts[1]) if len(parts) > 1 else 1000
        return spec, ismcts_agent(iterations=iterations, rng=rng)
    if spec.startswith("greedy:"):
        return spec, greedy_agent(load_checkpoint(spec[len("greedy:"):]))
    if spec.startswith(("pimc:", "pimc-infer:", "pimc-belief:")):
        from .pimc import pimc_agent

        infer = spec.startswith("pimc-infer:")
        belief = spec.startswith("pimc-belief:")
        rest = spec.split(":", 1)[1]
        parts = rest.split(":")
        path = parts[0]
        worlds = int(parts[1]) if len(parts) > 1 else 32
        mode = parts[2] if len(parts) > 2 else "rollout"
        net = load_checkpoint(path)
        return spec, pimc_agent(
            net, num_worlds=worlds, mode=mode, rng=rng,
            likelihood_weighting=infer, belief_sampling=belief,
        )
    raise ValueError(f"specifica agente sconosciuta: {spec!r}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Torneo round-robin con CI")
    parser.add_argument("--agents", nargs="+", required=True)
    parser.add_argument(
        "--hands", type=int, default=400,
        help="mani per confronto (coppie duplicate: 400 mani = 200 smazzate x 2 sedili)",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    seed_rng = random.Random(args.seed)

    agents = []
    for spec in args.agents:
        name, agent = build_agent(spec, seed_rng.randrange(2**31))
        agents.append((name, agent))
        print(f"agente: {name}", flush=True)

    print(f"\n{args.hands} mani per confronto (coppie duplicate a sedili invertiti)\n", flush=True)

    wins_row = {name: 0 for name, _ in agents}
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            name_i, agent_i = agents[i]
            name_j, agent_j = agents[j]
            result = play_match(
                agent_i, agent_j, num_hands=args.hands, seed=seed_rng.randrange(2**31),
            )
            print(f"{name_i}  vs  {name_j}:\n  {result.summary()}", flush=True)
            if result.avg_score_diff > 0:
                wins_row[name_i] += 1
            elif result.avg_score_diff < 0:
                wins_row[name_j] += 1

    print("\nclassifica (confronti diretti vinti per score diff):", flush=True)
    for name, won in sorted(wins_row.items(), key=lambda kv: -kv[1]):
        print(f"  {won}  {name}", flush=True)


if __name__ == "__main__":
    main()
