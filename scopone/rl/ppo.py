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

from .network import ActorCriticNet
from .returns import TrainingSample


def ppo_update(
    net: ActorCriticNet,
    optimizer: torch.optim.Optimizer,
    samples: list[TrainingSample],
    *,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.02,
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
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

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

        loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_mean
        loss.backward()
        optimizer.step()

        stats = {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy_mean.item()),
        }

    return stats
