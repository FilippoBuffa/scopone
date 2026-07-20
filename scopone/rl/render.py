"""Debug: gioca e stampa a terminale una mano tra due agenti espliciti
(rete allenata da un checkpoint, euristica, o random), per vedere
concretamente come gioca un agente allenato.

Quando un lato e' una rete (checkpoint), ogni mossa viene accompagnata dallo
scarto di valore stimato dal critico tra la mossa migliore e la peggiore tra
le alternative legali disponibili in quel momento ("momento critico" se lo
scarto e' grande: poche mosse buone, sbagliare costa caro).

Uso:
  python -m scopone.rl.render --team0 checkpoints/net_iter150.pt --team1 random
  python -m scopone.rl.render --team0 checkpoints/net_iter150.pt --team1 heuristic
  python -m scopone.rl.render --team0 checkpoints/net_iter150.pt --team1 checkpoints/net_iter15.pt
"""

from __future__ import annotations

import argparse
import random

from ..cards import card_name
from ..engine import is_terminal, new_deal
from ..engine import step as engine_step
from ..render import render_mask
from ..scoring import score_hand
from ..state import team_of
from .analysis import critical_moment_spread
from .evaluate import Agent, greedy_agent, heuristic_agent, load_checkpoint, random_agent
from .network import ActorCriticNet

CRITICAL_SPREAD_THRESHOLD = 1.0


def play_and_render(
    team0_agent: Agent, team0_label: str,
    team1_agent: Agent, team1_label: str,
    seed: int | None = None,
    team0_net: ActorCriticNet | None = None,
    team1_net: ActorCriticNet | None = None,
) -> None:
    state = new_deal(seed=seed)

    print(f"=== Nuova mano (seed={seed}) ===")
    print(f"Squadra 0 (giocatori 0,2): {team0_label}")
    print(f"Squadra 1 (giocatori 1,3): {team1_label}")
    print()
    for player in range(4):
        team_label = team0_label if team_of(player) == 0 else team1_label
        print(f"Giocatore {player} [{team_label}]: {render_mask(state.hands[player])}")
    print()

    turn = 1
    while not is_terminal(state):
        player = state.current_player
        agent = team0_agent if team_of(player) == 0 else team1_agent
        net_for_analysis = team0_net if team_of(player) == 0 else team1_net

        spread = None
        if net_for_analysis is not None:
            spread = critical_moment_spread(net_for_analysis, state, player)

        action = agent(state, player)
        state, info = engine_step(state, action)

        desc = f"[{turn:02d}] Giocatore {player} gioca {card_name(action.card)}"
        if action.capture:
            desc += f" -> cattura {render_mask(action.capture)}"
            if info["is_scopa"]:
                desc += "  SCOPA!"
        else:
            desc += " -> banca (nessuna cattura)"
        if spread is not None:
            desc += f"  [scarto valore mosse: {spread:.2f}]"
            if spread > CRITICAL_SPREAD_THRESHOLD:
                desc += "  <-- MOSSA CRITICA"
        print(desc)
        turn += 1

    print()
    print(f"Prese squadra 0: {render_mask(state.captured[0])}")
    print(f"Prese squadra 1: {render_mask(state.captured[1])}")

    breakdown = score_hand(state)
    print()
    print("=== Punteggio finale ===")
    print(f"Carte:     {breakdown.carte_count}  vince: {breakdown.carte_winner}")
    print(f"Denari:    {breakdown.denari_count}  vince: {breakdown.denari_winner}")
    print(f"Primiera:  {breakdown.primiera_value}  vince: {breakdown.primiera_winner}")
    print(f"Settebello vince: {breakdown.settebello_winner}")
    print(f"Scope:     {breakdown.scope}")
    print(
        f"PUNTI: squadra 0 [{team0_label}] = {breakdown.points[0]}, "
        f"squadra 1 [{team1_label}] = {breakdown.points[1]}"
    )


def _build_agent(spec: str, rng: random.Random) -> tuple[Agent, str, ActorCriticNet | None]:
    if spec == "random":
        return random_agent(rng), "random", None
    if spec == "heuristic":
        return heuristic_agent(), "heuristic", None
    if spec.startswith("pimc:"):
        from .pimc import pimc_agent

        net = load_checkpoint(spec[len("pimc:"):])
        return pimc_agent(net, rng=rng), spec, net
    net = load_checkpoint(spec)
    return greedy_agent(net), spec, net


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Mostra una mano giocata da agenti/checkpoint")
    parser.add_argument(
        "--team0", default="random",
        help="'random', 'heuristic', percorso di un checkpoint .pt, oppure "
             "'pimc:<checkpoint>' per giocarlo con la ricerca PIMC",
    )
    parser.add_argument(
        "--team1", default="random",
        help="'random', 'heuristic', percorso di un checkpoint .pt, oppure "
             "'pimc:<checkpoint>' per giocarlo con la ricerca PIMC",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    team0_agent, label0, net0 = _build_agent(args.team0, random.Random(args.seed))
    team1_agent, label1, net1 = _build_agent(
        args.team1, random.Random(None if args.seed is None else args.seed + 1),
    )

    play_and_render(
        team0_agent, label0, team1_agent, label1, seed=args.seed, team0_net=net0, team1_net=net1,
    )


if __name__ == "__main__":
    main()
