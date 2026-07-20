"""Aggiornamento PPO (Proximal Policy Optimization), con batching tensoriale.

Le advantage sono calcolate una volta sola in `returns.py` e restano fisse
per tutte le epoche di questo aggiornamento (come da pratica standard PPO);
log-probabilita', entropia e valore vengono invece ricalcolati ad ogni epoca
con i pesi correnti della rete.

A differenza della v1 (un forward pass alla volta in un loop Python), qui
tutto il batch viene impilato in pochi tensori e processato in blocco:
- le feature di stato (dimensione fissa) sono impilate direttamente in un
  tensore (N, obs_dim);
- le azioni candidate (numero variabile per ciascuna delle N decisioni)
  vengono appiattite in un unico tensore (somma_conteggi, action_dim); gli
  embedding di stato vengono ripetuti (`repeat_interleave`) tante volte
  quante sono le azioni di quella decisione, cosi' un solo forward pass
  batchato su `scorer` produce tutti i logit, poi divisi per decisione con
  `torch.split`.
Questo rende ogni epoca poche operazioni tensoriali grandi invece di
migliaia di piccole - la differenza che rende sensato usare la GPU.
"""

from __future__ import annotations

import numpy as np
import torch

from ..cards import NUM_CARDS
from .network import ActorCriticNet
from .returns import TrainingSample


def belief_labels_from_full_state(full_state_feats: torch.Tensor) -> torch.Tensor:
    """Estrae le etichette per la testa di belief dai full_state_feat gia'
    raccolti in self-play: le prime 4x40 dimensioni sono le mani nei 4 posti
    relativi (own, next, partner, prev). Per ogni carta in una delle 3 mani
    NASCOSTE l'etichetta e' l'indice del posto (0=next, 1=partner, 2=prev);
    per le carte visibili al giocatore (propria mano, tavolo, prese)
    l'etichetta e' -100 (ignore_index della cross-entropy). Etichette gratis:
    nessuna raccolta dati aggiuntiva."""
    hidden_hands = full_state_feats[:, NUM_CARDS:4 * NUM_CARDS].reshape(-1, 3, NUM_CARDS)
    present = hidden_hands.sum(dim=1)                      # (B, 40): 1 se nascosta
    labels = hidden_hands.argmax(dim=1)                    # (B, 40): posto 0..2
    return torch.where(present > 0.5, labels, torch.full_like(labels, -100))


def ppo_update(
    net: ActorCriticNet,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    *,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.02,
    belief_coef: float = 0.0,
    epochs: int = 4,
    device: torch.device | str = "cpu",
) -> dict:
    """Esegue `epochs` passate di aggiornamento PPO sul batch fornito.
    Ritorna un dizionario con le medie di policy loss, value loss ed entropia
    sull'ultima epoca (utile per il logging).

    Batch vuoto (nessun campione, es. in `train_dual.py` se per un intero
    batch una rete e' sempre stata sostituita dal pool/euristico) -> no-op,
    nessun passo di ottimizzazione, invece di un crash su `np.stack([])`."""
    if not samples:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "belief_loss": 0.0}

    device = torch.device(device)

    state_feats = torch.tensor(
        np.stack([s.state_feat for s in samples]), dtype=torch.float32, device=device,
    )
    full_state_feats = torch.tensor(
        np.stack([s.full_state_feat for s in samples]), dtype=torch.float32, device=device,
    )
    action_counts = [s.action_feats.shape[0] for s in samples]
    counts_tensor = torch.tensor(action_counts, device=device)
    all_action_feats = torch.tensor(
        np.concatenate([s.action_feats for s in samples], axis=0), dtype=torch.float32, device=device,
    )
    action_indices = torch.tensor([s.action_index for s in samples], dtype=torch.long, device=device)
    old_log_probs = torch.tensor([s.old_log_prob for s in samples], dtype=torch.float32, device=device)
    returns = torch.tensor([s.return_ for s in samples], dtype=torch.float32, device=device)
    advantages = torch.tensor([s.advantage for s in samples], dtype=torch.float32, device=device)

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    for _ in range(epochs):
        optimizer.zero_grad()

        state_embeds = net.torso(state_feats)                                  # (N, hidden)
        repeated_state_embeds = state_embeds.repeat_interleave(counts_tensor, dim=0)
        action_embeds = net.action_encoder(all_action_feats)                   # (sum_counts, action_embed)
        combined = torch.cat([repeated_state_embeds, action_embeds], dim=-1)
        flat_logits = net.scorer(combined).squeeze(-1)                         # (sum_counts,)

        new_log_probs = []
        entropies = []
        for logits, action_idx in zip(torch.split(flat_logits, action_counts), action_indices):
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs.append(dist.log_prob(action_idx))
            entropies.append(dist.entropy())
        new_log_probs = torch.stack(new_log_probs)
        entropies = torch.stack(entropies)

        critic_embeds = net.critic_torso(full_state_feats)
        values = net.value_head(critic_embeds).squeeze(-1)                     # (N,)

        ratio = torch.exp(new_log_probs - old_log_probs)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
        policy_loss = -torch.min(unclipped, clipped).mean()

        value_loss = ((values - returns) ** 2).mean()
        entropy_mean = entropies.mean()

        belief_loss = torch.zeros((), device=device)
        if belief_coef > 0.0:
            # riusa gli embedding di stato gia' calcolati per la policy
            belief_logits = net.belief_head(state_embeds).view(-1, NUM_CARDS, 3)
            labels = belief_labels_from_full_state(full_state_feats)
            belief_loss = torch.nn.functional.cross_entropy(
                belief_logits.reshape(-1, 3), labels.reshape(-1), ignore_index=-100,
            )

        loss = (policy_loss + value_coef * value_loss - entropy_coef * entropy_mean
                + belief_coef * belief_loss)
        loss.backward()
        optimizer.step()

        stats = {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_mean.item()),
            "belief_loss": float(belief_loss.item()),
        }

    return stats
