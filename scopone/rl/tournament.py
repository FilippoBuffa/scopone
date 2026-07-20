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
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from .evaluate import (
    Agent,
    EvalResult,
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


def _merge_results(chunks: list[EvalResult]) -> EvalResult:
    num_hands = sum(c.num_hands for c in chunks)
    return EvalResult(
        num_hands=num_hands,
        wins=sum(c.wins for c in chunks),
        losses=sum(c.losses for c in chunks),
        ties=sum(c.ties for c in chunks),
        avg_score_diff=sum(c.avg_score_diff * c.num_hands for c in chunks) / num_hands,
    )


def _play_chunk(payload) -> EvalResult:
    """Worker: ricostruisce gli agenti dalle specifiche (stringhe picklabili)
    e gioca un blocco di coppie duplicate. Ogni blocco ha il proprio seed di
    smazzate, quindi i blocchi sono indipendenti e sommabili."""
    torch.set_num_threads(1)
    spec_i, spec_j, num_hands, seed = payload
    rng = random.Random(seed)
    _, agent_i = build_agent(spec_i, rng.randrange(2**31))
    _, agent_j = build_agent(spec_j, rng.randrange(2**31))
    return play_match(agent_i, agent_j, num_hands=num_hands, seed=rng.randrange(2**31))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Torneo round-robin con CI")
    parser.add_argument("--agents", nargs="+", required=True)
    parser.add_argument(
        "--hands", type=int, default=400,
        help="mani per confronto (coppie duplicate: 400 mani = 200 smazzate x 2 sedili)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=24,
        help="processi paralleli: ogni confronto viene spezzato in blocchi di coppie "
             "duplicate distribuiti sui worker (0 = sequenziale). Con agenti di ricerca "
             "(ismcts, pimc rollout) la differenza e' tra ~1 ora e piu' di un giorno",
    )
    parser.add_argument(
        "--chunk-hands", type=int, default=50,
        help="mani per blocco (deve essere pari: le coppie duplicate non vanno spezzate)",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.chunk_hands % 2 != 0:
        raise SystemExit("--chunk-hands deve essere pari (coppie duplicate)")
    seed_rng = random.Random(args.seed)

    specs = list(args.agents)
    for spec in specs:
        build_agent(spec, 0)  # valida subito le specifiche (checkpoint inclusi)
        print(f"agente: {spec}", flush=True)

    print(f"\n{args.hands} mani per confronto (coppie duplicate a sedili invertiti)\n", flush=True)

    pairings = [(i, j) for i in range(len(specs)) for j in range(i + 1, len(specs))]
    tasks: list[tuple[int, tuple]] = []  # (indice pairing, payload)
    for pairing_index, (i, j) in enumerate(pairings):
        remaining = args.hands
        while remaining > 0:
            chunk = min(args.chunk_hands, remaining)
            tasks.append((pairing_index, (specs[i], specs[j], chunk, seed_rng.randrange(2**31))))
            remaining -= chunk

    total_chunks = len(tasks)
    print(f"{len(pairings)} confronti, {total_chunks} blocchi da <= {args.chunk_hands} mani, "
          f"{args.num_workers} worker\n", flush=True)

    chunk_results: dict[int, list[EvalResult]] = {p: [] for p in range(len(pairings))}
    start_time = time.time()

    def report_progress(done: int, pairing_index: int) -> None:
        # dopo ogni blocco: avanzamento globale, ETA lineare, e parziale
        # aggiornato del confronto a cui apparteneva il blocco
        i, j = pairings[pairing_index]
        partial = _merge_results(chunk_results[pairing_index])
        elapsed = time.time() - start_time
        eta_min = elapsed / done * (total_chunks - done) / 60
        print(
            f"[{done}/{total_chunks}] ({elapsed/60:.0f}min, ETA ~{eta_min:.0f}min)  "
            f"{specs[i]} vs {specs[j]}: parziale {partial.summary()}",
            flush=True,
        )

    if args.num_workers > 0:
        executor = ProcessPoolExecutor(
            max_workers=args.num_workers, mp_context=mp.get_context("spawn"),
        )
        try:
            futures = {
                executor.submit(_play_chunk, payload): pairing_index
                for pairing_index, payload in tasks
            }
            for done, future in enumerate(as_completed(futures), start=1):
                pairing_index = futures[future]
                chunk_results[pairing_index].append(future.result())
                report_progress(done, pairing_index)
        finally:
            executor.shutdown()
    else:
        for done, (pairing_index, payload) in enumerate(tasks, start=1):
            chunk_results[pairing_index].append(_play_chunk(payload))
            report_progress(done, pairing_index)

    print(flush=True)

    wins_row = {spec: 0 for spec in specs}
    for pairing_index, (i, j) in enumerate(pairings):
        result = _merge_results(chunk_results[pairing_index])
        print(f"{specs[i]}  vs  {specs[j]}:\n  {result.summary()}", flush=True)
        if result.avg_score_diff > 0:
            wins_row[specs[i]] += 1
        elif result.avg_score_diff < 0:
            wins_row[specs[j]] += 1

    print("\nclassifica (confronti diretti vinti per score diff):", flush=True)
    for name, won in sorted(wins_row.items(), key=lambda kv: -kv[1]):
        print(f"  {won}  {name}", flush=True)


if __name__ == "__main__":
    main()
