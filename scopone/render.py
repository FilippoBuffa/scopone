"""Utility di debug: gioca una mano (o una partita intera) con 4 agenti
random e la stampa a terminale, per un'ispezione visiva delle regole.

Uso:
  python -m scopone.render [seed]                    # una singola mano
  python -m scopone.render match [seed] [target]     # partita a piu' mani
"""

from __future__ import annotations

import random
import sys

from .cards import card_name, iter_cards
from .engine import is_terminal, legal_actions, new_deal, result, step
from .match import DEFAULT_TARGET_SCORE, new_match, step_hand
from .scoring import score_hand


def render_mask(mask: int) -> str:
    names = [card_name(c) for c in iter_cards(mask)]
    return ", ".join(names) if names else "(vuoto)"


def play_and_render(seed: int | None = None) -> None:
    state = new_deal(seed=seed)
    agent_rng = random.Random(seed)

    print(f"=== Nuova mano (seed={seed}) ===")
    for player in range(4):
        print(f"Giocatore {player}: {render_mask(state.hands[player])}")
    print()

    turn = 1
    while not is_terminal(state):
        player = state.current_player
        actions = legal_actions(state)
        action = agent_rng.choice(actions)

        state, info = step(state, action)

        desc = f"[{turn:02d}] Giocatore {player} gioca {card_name(action.card)}"
        if action.capture:
            desc += f" -> cattura {render_mask(action.capture)}"
            if info["is_scopa"]:
                desc += "  SCOPA!"
        else:
            desc += " -> banca (nessuna cattura)"
        print(desc)
        turn += 1

    print()
    print(f"Tavolo residuo: {render_mask(state.table)}")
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
    print(f"PUNTI TOTALI: squadra 0 = {breakdown.points[0]}, squadra 1 = {breakdown.points[1]}")

    assert result(state) == breakdown.points


def play_and_render_match(seed: int | None = None, target_score: int = DEFAULT_TARGET_SCORE) -> None:
    match = new_match(seed=seed, target_score=target_score)
    agent_rng = random.Random(seed)

    print(f"=== Nuova partita (seed={seed}, soglia={target_score}) ===")

    while not match.finished:
        hand_number = match.hand_number
        dealer = match.dealer
        print(
            f"\n--- Mano {hand_number} | mazziere: giocatore {dealer} | "
            f"punteggio prima della mano: squadra 0 = {match.scores[0]}, squadra 1 = {match.scores[1]} ---"
        )

        info: dict = {}
        while "hand_breakdown" not in info:
            actions = legal_actions(match.hand)
            action = agent_rng.choice(actions)
            match, info = step_hand(match, action)

        breakdown = info["hand_breakdown"]
        print(
            f"Punti mano {hand_number}: squadra 0 = {breakdown.points[0]}, "
            f"squadra 1 = {breakdown.points[1]} "
            f"(carte={breakdown.carte_count}, denari={breakdown.denari_count}, "
            f"primiera={breakdown.primiera_value}, settebello={breakdown.settebello_winner}, "
            f"scope={breakdown.scope})"
        )

    print(f"\n=== Partita finita dopo {match.hand_number} mani ===")
    print(f"Punteggio finale: squadra 0 = {match.scores[0]}, squadra 1 = {match.scores[1]}")
    print(f"Vince la squadra {match.winner}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "match":
        seed_arg = int(sys.argv[2]) if len(sys.argv) > 2 else None
        target_arg = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_TARGET_SCORE
        play_and_render_match(seed_arg, target_arg)
    else:
        seed_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
        play_and_render(seed_arg)
