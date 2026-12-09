# Scopone

A fast engine for **Scopone Scientifico** (the classic Italian four-player card game) and a reinforcement-learning agent that plays it: PPO self-play, search on top of the policy (PIMC and ISMCTS), and expert iteration.

Detailed design notes, the pitfalls found along the way and their fixes are in [`docs/APPROCCIO.md`](docs/APPROCCIO.md) (in Italian).

## Why this game is hard

Scopone is a **four-player, two-team, imperfect-information** game: every player sees only their own hand, the legal moves change every turn, and the value of a move often shows up only at the end of the hand. It is a small but honest testbed for the techniques used in games like DouDizhu and Mahjong (DouZero, Suphx).

## What is inside

| Area | Highlights |
| --- | --- |
| Game engine (`scopone/`) | Cards as integers and sets of cards as 40-bit bitmasks; immutable game state; full rules (mandatory captures, sum combinations, scopa) and scoring (cards, coins, settebello, primiera, scope) |
| Network (`rl/network.py`) | Actor-critic with **per-action scoring** (one logit per legal move, no fixed action head); **centralized critic** that sees all four hands during training only; auxiliary **belief head** that predicts who holds each hidden card |
| Features (`rl/features.py`) | Expert cues computed explicitly: unseen copies per rank, declined scope, *spariglio* parity, scopa vulnerability of the table each move leaves |
| Training (`rl/train_dual.py`, `rl/ppo.py`) | PPO self-play with a potential-based dense reward (telescopes exactly to the real score), GAE, entropy decay, historical opponent pool and a heuristic sparring bot; 24 persistent CPU workers (~8.6x faster self-play) |
| Search (`rl/pimc.py`, `rl/ismcts.py`) | PIMC over sampled worlds with a policy prior (PUCT-style); world sampling weighted by declined scope, history likelihood under the policy, or the belief head; SO-ISMCTS baseline without a network |
| Expert iteration (`rl/expert_iteration.py`) | Search plays all four seats, the network is distilled on **soft targets**; AlphaZero-style gating keeps a new network only if it does not lose to the current best |
| Evaluation (`rl/evaluate.py`, `rl/tournament.py`) | **Duplicate pairs** (every deal played twice with seats swapped), Wilson 95% confidence intervals, round-robin tournament across heterogeneous agents, exploiter training as a worst-case check |

83 unit tests cover the rules, scoring, features, returns, search and the training loop.

## Lessons that shaped the project

- **Seat bias is huge.** Two identical heuristic bots: team 0 wins only 34% of hands, because it always opens on an empty table. Every fixed-seat evaluation was wrong by 10 to 15 points until all evaluations moved to duplicate pairs.
- **Small samples lie.** A greedy baseline measured at 61% on 100 hands turned out to be 51% on 300. Nothing is concluded from fewer than 300 duplicate pairs, always with confidence intervals.
- **Beating one weak opponent proves little.** The heuristic bot opens worse than random, so strength is measured in a multi-opponent tournament that includes ISMCTS, the published baseline for this game.
- **Search without a prior can be worse than the policy.** With a noisy evaluator, pure search picked worse moves than the network alone; adding the policy prior fixed it.

## Preliminary results

Against the heuristic bot, duplicate pairs. These numbers are **indicative, not conclusive**: samples are small and several variables change between rows (see `docs/APPROCCIO.md`, section 5.2).

| Agent | Hands | Win rate | Points per hand |
| --- | --- | --- | --- |
| Greedy policy | 300 | 51.0% | +0.91 |
| PIMC, critic + prior, 32 worlds | 150 | 55.3% | +1.25 |
| PIMC, rollout + prior, 16 worlds | 60 | 65.0% | +1.95 |

The reference measurement is the round-robin tournament below.

## Quick start

```bash
python3.10 -m venv venv && source venv/bin/activate
pip install -e .            # numpy, torch
pytest                      # run the test suite

# PPO self-play (two networks, one per GPU)
python -m scopone.rl.train_dual --iterations 1000 --hands-per-batch 1024

# Expert iteration on top of the best checkpoint
python -m scopone.rl.expert_iteration --init <checkpoint> --mode rollout \
    --worlds 16 --rounds 20 --hands-per-round 512 --num-workers 28

# Round-robin tournament with confidence intervals
python -m scopone.rl.tournament --hands 400 --agents \
    heuristic ismcts:2000 greedy:<checkpoint> pimc:<checkpoint>:32:rollout

# Watch a hand (random, heuristic, a checkpoint, or pimc:<checkpoint>)
python -m scopone.rl.render --team0 pimc:<checkpoint> --team1 heuristic
```

Checkpoints are not stored in the repository.

## References

- Di Palma, Lanzi, *Traditional Wisdom and MCTS Face-to-Face in the Card Game Scopone*, IEEE Transactions on Games, 2018 ([arXiv:1807.06813](https://arxiv.org/abs/1807.06813))
- Zha et al., *DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning* ([arXiv:2106.06135](https://arxiv.org/abs/2106.06135))
- Anthony, Tian, Barber, *Thinking Fast and Slow with Deep Learning and Tree Search* (expert iteration)
- Schulman et al., *Proximal Policy Optimization* and *Generalized Advantage Estimation*

## Author

Filippo Buffa, M.Sc. in Mathematical Engineering (Politecnico di Torino). Built with AI-assisted development (Claude Code); design, experiments and evaluation methodology are my own.
