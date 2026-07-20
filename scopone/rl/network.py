"""Rete attore-critico per lo Scopone.

L'attore assegna un punteggio (logit) a ciascuna azione candidata combinando
l'embedding dello stato (dall'information set del giocatore di turno) con
l'embedding della singola azione - questo gestisce in modo naturale uno
spazio di azioni di dimensione variabile (il numero di mosse legali cambia
ad ogni turno) senza bisogno di un action-mask su un head a dimensione fissa.

Il critico e' una rete separata che vede lo stato completo (CTDE): usata
solo in training per stimare il valore, mai per scegliere l'azione.

Per semplicita' (v1, cfr. piano), le funzioni operano su un singolo stato
alla volta (nessun batching tensoriale); a questa scala e' ininfluente sulla
velocita' di training.
"""

from __future__ import annotations

import torch
from torch import nn

from .features import ACTION_DIM, FULL_STATE_DIM, OBSERVATION_DIM


class ActorCriticNet(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBSERVATION_DIM,
        action_dim: int = ACTION_DIM,
        full_state_dim: int = FULL_STATE_DIM,
        hidden_dim: int = 128,
        action_embed_dim: int = 64,
        scorer_hidden_dim: int = 64,
    ):
        super().__init__()

        self.torso = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, action_embed_dim), nn.ReLU(),
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim + action_embed_dim, scorer_hidden_dim), nn.ReLU(),
            nn.Linear(scorer_hidden_dim, 1),
        )

        self.critic_torso = nn.Sequential(
            nn.Linear(full_state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)

    def actor_logits(self, state_feat: torch.Tensor, action_feats: torch.Tensor) -> torch.Tensor:
        """state_feat: (obs_dim,). action_feats: (N, action_dim). Ritorna (N,) logit,
        uno per ciascuna delle N azioni candidate (tipicamente le sole azioni legali)."""
        state_emb = self.torso(state_feat)
        state_emb_rep = state_emb.unsqueeze(0).expand(action_feats.shape[0], -1)
        action_emb = self.action_encoder(action_feats)
        combined = torch.cat([state_emb_rep, action_emb], dim=-1)
        return self.scorer(combined).squeeze(-1)

    def value(self, full_state_feat: torch.Tensor) -> torch.Tensor:
        """full_state_feat: (full_state_dim,). Ritorna uno scalare (stima del
        ritorno atteso per la squadra del giocatore di turno)."""
        emb = self.critic_torso(full_state_feat)
        return self.value_head(emb).squeeze(-1)
