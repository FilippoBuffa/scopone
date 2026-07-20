"""Rappresentazione delle carte e utility sui bitmask a 40 bit.

Una carta e' un intero 0..39: suit = card // 10, rank = (card % 10) + 1.
Un insieme di carte (mano, tavolo, prese) e' un bitmask Python int a 40 bit,
dove il bit `card` e' acceso se la carta e' presente nell'insieme.
"""

from __future__ import annotations

SUITS = ("denari", "coppe", "bastoni", "spade")
DENARI, COPPE, BASTONI, SPADE = range(4)

RANK_NAMES = {
    1: "Asso", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "Fante", 9: "Cavallo", 10: "Re",
}

NUM_CARDS = 40
NUM_RANKS = 10
FULL_DECK_MASK = (1 << NUM_CARDS) - 1

# Valori primiera per rank (1..10). Il 7 vale piu' di tutti gli altri,
# poi 6, asso, 5, 4, 3, 2, e le figure (8,9,10) valgono 10 come le carte basse.
PRIMIERA_VALUE = {
    1: 16, 2: 12, 3: 13, 4: 14, 5: 15, 6: 18, 7: 21,
    8: 10, 9: 10, 10: 10,
}


def card_id(suit: int, rank: int) -> int:
    """Costruisce l'id carta 0..39 da seme (0..3) e rank (1..10)."""
    return suit * 10 + (rank - 1)


def suit_of(card: int) -> int:
    return card // 10


def rank_of(card: int) -> int:
    return (card % 10) + 1


def card_name(card: int) -> str:
    return f"{RANK_NAMES[rank_of(card)]} di {SUITS[suit_of(card)]}"


SETTEBELLO = card_id(DENARI, 7)


def bit(card: int) -> int:
    return 1 << card


def has_card(mask: int, card: int) -> bool:
    return bool(mask & bit(card))


def add_card(mask: int, card: int) -> int:
    return mask | bit(card)


def remove_card(mask: int, card: int) -> int:
    return mask & ~bit(card)


def count(mask: int) -> int:
    return bin(mask).count("1")


def iter_cards(mask: int):
    """Itera le carte (id 0..39) presenti nel bitmask, in ordine crescente."""
    while mask:
        low = mask & (-mask)
        card = low.bit_length() - 1
        yield card
        mask &= mask - 1


def cards_of_suit_mask(suit: int) -> int:
    m = 0
    for rank in range(1, 11):
        m |= bit(card_id(suit, rank))
    return m
