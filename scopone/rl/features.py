"""Codifica di osservazioni/stato/azioni in vettori numerici per la rete.

Tre funzioni:
- `encode_observation`: cio' che l'attore puo' vedere (information set del
  giocatore di turno) -> usata dalla policy.
- `encode_full_state`: stato completo (tutte e 4 le mani), riordinato in modo
  relativo al giocatore di turno -> usata SOLO dal critico centralizzato
  (CTDE), mai passata alla policy.
- `encode_action`: una singola azione candidata (carta + cattura) -> usata
  per lo scoring azione-per-azione dell'attore.

Entrambe `encode_observation` ed `encode_full_state` includono anche lo
storico "chi ha giocato quale carta" (informazione pubblica, visibile a
chiunque sia al tavolo): per ciascuno dei 4 posti, relativo al giocatore di
turno (se stesso, prossimo avversario, compagno, avversario precedente), un
vettore multi-hot delle carte che quel posto ha gia' giocato in questa mano.

Includono anche, per ciascuno dei 4 posti relativi, un vettore 10-dim delle
occasioni di scopa che quel posto ha rifiutato (giocato una carta diversa
pur potendo, con un'altra carta di quel rank, svuotare il tavolo) - un forte
indizio (calcolato esplicitamente, non lasciato "scoprire" alla rete da una
sequenza grezza) che quel giocatore probabilmente non abbia carte di quel
rank. Cfr. `rules._declined_scopa_ranks` per il calcolo, gia' incrementale
in `GameState.declined_scopa`.
"""

from __future__ import annotations

import numpy as np

from ..cards import FULL_DECK_MASK, NUM_CARDS, NUM_RANKS, bit, iter_cards, rank_of
from ..engine import Observation
from ..rules import Action
from ..state import GameState, team_of

# Normalizzazione blanda per il conteggio scope (raramente > 4-5 a mano).
_SCOPE_NORM = 5.0

_NUM_SEATS = 4

OBSERVATION_DIM = NUM_CARDS * 8 + _NUM_SEATS * NUM_RANKS + 2 * NUM_RANKS + 3   # 383
FULL_STATE_DIM = NUM_CARDS * 11 + _NUM_SEATS * NUM_RANKS + 2 * NUM_RANKS + 3  # 503
ACTION_DIM = NUM_CARDS * 2 + 2                                                # 82


def mask_to_vector(mask: int, size: int = NUM_CARDS) -> np.ndarray:
    vec = np.zeros(size, dtype=np.float32)
    for card in iter_cards(mask):
        vec[card] = 1.0
    return vec


def _played_by_seat_vectors(
    history: tuple[tuple[int, int, int], ...], player: int,
) -> list[np.ndarray]:
    """4 vettori (own, next_opponent, partner, prev_opponent) multi-hot delle
    carte gia' giocate da ciascun posto relativo, dedotti dallo storico."""
    seats = [(player + i) % 4 for i in range(4)]
    seat_to_relative_index = {seat: i for i, seat in enumerate(seats)}
    vectors = [np.zeros(NUM_CARDS, dtype=np.float32) for _ in range(4)]
    for played_by, card, _capture in history:
        vectors[seat_to_relative_index[played_by]][card] = 1.0
    return vectors


def _declined_scopa_vectors(
    declined_scopa: tuple[int, int, int, int], player: int,
) -> list[np.ndarray]:
    """4 vettori (own, next_opponent, partner, prev_opponent) 10-dim: bit
    (rank - 1) a 1 se quel posto ha rifiutato un'occasione di scopa per
    quel rank in questa mano."""
    seats = [(player + i) % 4 for i in range(4)]
    vectors = []
    for seat in seats:
        vec = np.zeros(NUM_RANKS, dtype=np.float32)
        mask = declined_scopa[seat]
        for rank in range(1, NUM_RANKS + 1):
            if mask & (1 << (rank - 1)):
                vec[rank - 1] = 1.0
        vectors.append(vec)
    return vectors


def unseen_by_rank(known: int) -> np.ndarray:
    """Vettore 10-dim: per ciascun rank, quante copie (0-4, normalizzate /4)
    NON sono in `known` - cioe' quante sono ancora nascoste nelle mani degli
    altri giocatori dal punto di vista di chi conosce solo `known` (tipicamente
    propria mano + tavolo + entrambe le prese, le uniche carte "certe" per un
    giocatore in un dato momento). Segnale di rischio esplicito: un rank con
    molte copie ancora nascoste e' pericoloso da scartare su tavolo vuoto."""
    vec = np.zeros(NUM_RANKS, dtype=np.float32)
    for card in iter_cards(FULL_DECK_MASK & ~known):
        vec[rank_of(card) - 1] += 1.0
    return vec / 4.0


def spariglio_parity(captured_all: int) -> np.ndarray:
    """Vettore 10-dim: per ciascun rank, 1 se il rank e' "sparigliato" (un
    numero DISPARI di copie e' gia' stato catturato, quindi ne resta in gioco
    un numero dispari). Concetto centrale della teoria umana dello Scopone:
    i rank sparigliati determinano chi controlla il finale di mano e le
    ultime prese. Informazione pubblica (le prese si vedono), qui calcolata
    esplicitamente invece che lasciata dedurre dai one-hot delle prese."""
    counts = np.zeros(NUM_RANKS, dtype=np.int32)
    for card in iter_cards(captured_all):
        counts[rank_of(card) - 1] += 1
    return (counts % 2).astype(np.float32)


def encode_observation(obs: Observation) -> np.ndarray:
    known = obs.own_hand | obs.table | obs.captured_own_team | obs.captured_opponent_team
    return np.concatenate([
        mask_to_vector(obs.own_hand),
        mask_to_vector(obs.table),
        mask_to_vector(obs.captured_own_team),
        mask_to_vector(obs.captured_opponent_team),
        *_played_by_seat_vectors(obs.history, obs.player),
        *_declined_scopa_vectors(obs.declined_scopa, obs.player),
        unseen_by_rank(known),
        spariglio_parity(obs.captured_own_team | obs.captured_opponent_team),
        np.array([
            obs.scope_own_team / _SCOPE_NORM,
            obs.scope_opponent_team / _SCOPE_NORM,
            obs.cards_left / NUM_CARDS,
        ], dtype=np.float32),
    ])


def encode_full_state(state: GameState, player: int) -> np.ndarray:
    """Stato completo visto "da dietro le quinte", riordinato a partire dal
    giocatore `player`: (own, next_opponent, partner, prev_opponent). Il
    partner e' sempre a `player + 2` dato che `team_of(p) == p % 2`.
    """
    seats = [(player + i) % 4 for i in range(4)]
    team = team_of(player)
    opponent_team = 1 - team

    hand_vectors = [mask_to_vector(state.hands[seat]) for seat in seats]

    # "Conosciuto" qui e' definito dal punto di vista epistemico di `player`
    # (propria mano + tavolo + entrambe le prese), NON dall'onniscienza del
    # critico - le altre 3 mani, benche' presenti altrove in questo vettore
    # (CTDE), non contano come "note" per questo segnale di rischio: deve
    # restare coerente con `encode_observation`, dato che lo stesso scalare
    # per-rank viene anche passato allo scorer via `encode_action`.
    known = state.hands[player] | state.table | state.captured[team] | state.captured[opponent_team]

    return np.concatenate(hand_vectors + [
        mask_to_vector(state.table),
        mask_to_vector(state.captured[team]),
        mask_to_vector(state.captured[opponent_team]),
        *_played_by_seat_vectors(state.history, player),
        *_declined_scopa_vectors(state.declined_scopa, player),
        unseen_by_rank(known),
        spariglio_parity(state.captured[0] | state.captured[1]),
        np.array([
            state.scope[team] / _SCOPE_NORM,
            state.scope[opponent_team] / _SCOPE_NORM,
            state.cards_left / NUM_CARDS,
        ], dtype=np.float32),
    ])


def _resulting_table_scopa_danger(action: Action, table: int, unseen: np.ndarray) -> float:
    """Quante copie nascoste (normalizzate /4) possono fare scopa sul tavolo
    che questa azione lascia. Il tavolo risultante e' catturabile per intero
    da UNA carta se e solo se la somma dei suoi rank e' un rank valido
    (1..10): con una sola carta in tavola e' il match diretto (obbligatorio),
    con piu' carte e' la combinazione a somma che copre tutto il tavolo
    (sempre tra le opzioni legali, dato che nessuna carta del tavolo puo'
    avere rank uguale alla somma quando le altre sommano almeno 1). Copre sia
    le banche (incluso lo scarto su tavolo vuoto: il tavolo risultante e' la
    sola carta scartata) sia le catture che lasciano un tavolo a somma bassa."""
    if action.capture:
        new_table = table & ~action.capture
    else:
        new_table = table | bit(action.card)
    rank_sum = sum(rank_of(c) for c in iter_cards(new_table))
    if 1 <= rank_sum <= NUM_RANKS:
        return float(unseen[rank_sum - 1])
    return 0.0


def encode_action(action: Action, unseen_by_rank: np.ndarray, table: int) -> np.ndarray:
    """`unseen_by_rank`: il vettore 10-dim prodotto da `unseen_by_rank` per lo
    stesso stato/osservazione da cui proviene `action` - passato esplicitamente
    (invece di ricalcolato qui) perche' e' condiviso da tutte le azioni
    candidate di una stessa decisione. `table`: bitmask del tavolo PRIMA
    dell'azione. I due scalari finali: copie nascoste del rank giocato
    (indizio di quanto la carta 'scopre' la propria mano) e pericolo di scopa
    sul tavolo risultante (cfr. `_resulting_table_scopa_danger`)."""
    card_vec = np.zeros(NUM_CARDS, dtype=np.float32)
    card_vec[action.card] = 1.0
    tail = np.array([
        unseen_by_rank[rank_of(action.card) - 1],
        _resulting_table_scopa_danger(action, table, unseen_by_rank),
    ], dtype=np.float32)
    return np.concatenate([card_vec, mask_to_vector(action.capture), tail])
