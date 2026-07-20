"""Calcolo di ritorni e vantaggi a partire dalle traiettorie di self-play.

Vantaggi via GAE (Generalized Advantage Estimation, Schulman et al. 2016):
`gae_lambda` interpola tra il vantaggio a 1 passo del critico (lambda=0,
basso rumore ma distorto quanto il critico) e il puro ritorno Montecarlo
(lambda=1, non distorto ma rumoroso - il comportamento originale di questo
modulo). Con reward denso da potential shaping e valori del critico gia'
registrati per ogni step (cfr. `selfplay.Step.value`), lambda intermedi
(~0.95) tagliano la varianza del gradiente: utile perche' le preferenze
sottili (es. differenze attese di ~0.3 punti tra due scarti) affogano nel
rumore dei ritorni Montecarlo puri."""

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


def to_training_samples(
    trajectories: list[Trajectory], gamma: float, gae_lambda: float = 1.0,
) -> list[TrainingSample]:
    """Con `gae_lambda=1.0` (default) riproduce esattamente il ritorno
    Montecarlo scontato con vantaggio = ritorno - valore (il comportamento
    storico); valori piu' bassi introducono il bootstrap del critico secondo
    GAE. Il valore successivo all'ultimo step e' 0: la mano e' finita e il
    reward denso ha gia' incassato tutto il punteggio."""
    samples: list[TrainingSample] = []
    for traj in trajectories:
        rewards = [s.reward for s in traj.steps]
        values = [s.value for s in traj.steps]

        advantages = [0.0] * len(rewards)
        gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * next_value - values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae
            next_value = values[t]

        for step, advantage, value in zip(traj.steps, advantages, values):
            samples.append(TrainingSample(
                state_feat=step.state_feat,
                action_feats=step.action_feats,
                action_index=step.action_index,
                old_log_prob=step.old_log_prob,
                full_state_feat=step.full_state_feat,
                return_=advantage + value,
                advantage=advantage,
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
