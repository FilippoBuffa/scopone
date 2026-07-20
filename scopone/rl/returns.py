"""Calcolo di ritorni scontati e vantaggi a partire dalle traiettorie di
self-play.

Ricompensa puramente terminale (differenza punti a fine mano, cfr. piano):
niente GAE, dato l'orizzonte breve (~10 passi a giocatore) - basta un ritorno
Montecarlo scontato con vantaggio = ritorno - valore stimato dal critico al
momento della decisione.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .selfplay import Trajectory


@dataclass
class TrainingSample:
    state_feat: np.ndarray
    action_feats: np.ndarray
    action_index: int
    old_log_prob: float
    full_state_feat: np.ndarray
    return_: float
    advantage: float


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def to_training_samples(trajectories: list[Trajectory], gamma: float) -> list[TrainingSample]:
    samples: list[TrainingSample] = []
    for traj in trajectories:
        rewards = [s.reward for s in traj.steps]
        values = [s.value for s in traj.steps]
        returns = discounted_returns(rewards, gamma)
        for step, ret in zip(traj.steps, returns):
            samples.append(TrainingSample(
                state_feat=step.state_feat,
                action_feats=step.action_feats,
                action_index=step.action_index,
                old_log_prob=step.old_log_prob,
                full_state_feat=step.full_state_feat,
                return_=ret,
                advantage=ret - step.value,
            ))
    return samples


def normalize_advantages(samples: list[TrainingSample]) -> None:
    """Normalizza le advantage IN PLACE su tutto il batch (media 0, std 1)."""
    if not samples:
        return
    arr = np.array([s.advantage for s in samples], dtype=np.float32)
    std = arr.std()
    denom = std if std > 1e-6 else 1.0
    mean = arr.mean()
    for sample, value in zip(samples, arr):
        sample.advantage = float((value - mean) / denom)
