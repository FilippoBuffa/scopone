"""Generazione parallela del self-play duale su piu' processi CPU.

Il collo di bottiglia del training e' la generazione delle mani: un loop
Python sequenziale, una mossa alla volta, con forward pass singoli su reti
minuscole - le GPU restano in idle quasi totale (cfr. DouZero, che genera
migliaia di mani al secondo con attori paralleli). Qui il batch di ogni
iterazione viene spartito tra `num_workers` processi worker persistenti, che
giocano su CPU (per reti cosi' piccole il forward su CPU costa microsecondi
e 32 core battono comodamente una GPU usata un'inferenza alla volta).

Architettura:
- worker avviati una volta sola con contesto `spawn` (obbligatorio: il
  processo padre ha CUDA inizializzato, `fork` non e' sicuro) e pilotati via
  Pipe; ogni iterazione ricevono gli state_dict correnti di `net_a`/`net_b`
  e producono le traiettorie del proprio spicchio di mani;
- i checkpoint congelati del pool cambiano solo ogni `eval_every`
  iterazioni: vengono trasmessi UNA volta per worker (chiave incrementale) e
  messi in cache nel worker; ad ogni task viaggiano solo le chiavi attive,
  e il worker scarta dalla cache le reti non piu' referenziate;
- le traiettorie tornano al padre come dataclass numpy picklabili, pronte
  per `to_training_samples` + `ppo_update` su GPU.
"""

from __future__ import annotations

import multiprocessing as mp
import random

import torch

from .network import ActorCriticNet
from .selfplay import Trajectory, generate_selfplay_batch_dual


def _cpu_state_dict(net: ActorCriticNet) -> dict:
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def _worker_main(conn, arch: dict) -> None:
    torch.set_num_threads(1)
    live = {"a": ActorCriticNet(**arch), "b": ActorCriticNet(**arch)}
    pool_cache: dict[int, ActorCriticNet] = {}

    while True:
        task = conn.recv()
        if task is None:
            conn.close()
            return

        for key, state_dict in task["new_pool_entries"]:
            net = ActorCriticNet(**arch)
            net.load_state_dict(state_dict)
            net.eval()
            for param in net.parameters():
                param.requires_grad_(False)
            pool_cache[key] = net

        active = set(task["pool_keys_a"]) | set(task["pool_keys_b"])
        for key in [k for k in pool_cache if k not in active]:
            del pool_cache[key]

        live["a"].load_state_dict(task["state_dict_a"])
        live["b"].load_state_dict(task["state_dict_b"])

        trajectories = generate_selfplay_batch_dual(
            live["a"], live["b"], task["num_hands"], seed=task["seed"],
            pool_a=[pool_cache[k] for k in task["pool_keys_a"]],
            pool_b=[pool_cache[k] for k in task["pool_keys_b"]],
            pool_opponent_prob=task["pool_opponent_prob"],
            heuristic_opponent_prob=task["heuristic_opponent_prob"],
        )
        conn.send(trajectories)


class ParallelDualSelfplay:
    """Gestisce i worker per `train_dual.py`. Il pool storico e' mantenuto
    qui come mapping chiave -> state_dict CPU (`register_pool_checkpoint`);
    il chiamante tiene solo le liste di chiavi attive per ciascuna rete."""

    def __init__(self, num_workers: int, arch: dict):
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for _ in range(num_workers):
            parent_conn, child_conn = ctx.Pipe()
            proc = ctx.Process(target=_worker_main, args=(child_conn, arch), daemon=True)
            proc.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(proc)
        self._pool_store: dict[int, dict] = {}
        self._known_keys: list[set[int]] = [set() for _ in self._conns]
        self._next_key = 0

    def register_pool_checkpoint(self, net: ActorCriticNet) -> int:
        key = self._next_key
        self._next_key += 1
        self._pool_store[key] = _cpu_state_dict(net)
        return key

    def prune_pool(self, active_keys: set[int]) -> None:
        for key in [k for k in self._pool_store if k not in active_keys]:
            del self._pool_store[key]

    def generate(
        self,
        net_a: ActorCriticNet,
        net_b: ActorCriticNet,
        num_hands: int,
        seed: int | None,
        pool_keys_a: list[int],
        pool_keys_b: list[int],
        pool_opponent_prob: float,
        heuristic_opponent_prob: float,
    ) -> tuple[list[Trajectory], list[Trajectory]]:
        state_dict_a = _cpu_state_dict(net_a)
        state_dict_b = _cpu_state_dict(net_b)
        seed_rng = random.Random(seed)

        num_workers = len(self._conns)
        base, extra = divmod(num_hands, num_workers)
        active = set(pool_keys_a) | set(pool_keys_b)

        for index, conn in enumerate(self._conns):
            missing = active - self._known_keys[index]
            conn.send({
                "state_dict_a": state_dict_a,
                "state_dict_b": state_dict_b,
                "new_pool_entries": [(k, self._pool_store[k]) for k in sorted(missing)],
                "pool_keys_a": pool_keys_a,
                "pool_keys_b": pool_keys_b,
                "num_hands": base + (1 if index < extra else 0),
                "seed": seed_rng.randrange(2**31),
                "pool_opponent_prob": pool_opponent_prob,
                "heuristic_opponent_prob": heuristic_opponent_prob,
            })
            self._known_keys[index] = set(active)

        trajectories_a: list[Trajectory] = []
        trajectories_b: list[Trajectory] = []
        for conn in self._conns:
            traj_a, traj_b = conn.recv()
            trajectories_a.extend(traj_a)
            trajectories_b.extend(traj_b)
        return trajectories_a, trajectories_b

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
