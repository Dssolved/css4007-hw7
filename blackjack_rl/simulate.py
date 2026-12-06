"""Part D: play Gymnasium Blackjack-v1 and run the learners on what they observe.

Learners only ever receive (observation, action, reward, next observation, terminated).
Nothing here reads the hidden dealer card or the environment's internal state.
"""

import csv
import os

import gymnasium as gym
import numpy as np

from .core import END, HIT, STICK, MonteCarlo, ModelBased, QLearner, TD0, fixed_policy_action

ACTION_LIMIT = 100          # safety limit on player actions in one game
GAME_FIELDS = ["seed", "game", "step", "obs_sum", "obs_dealer", "obs_ace", "action", "reward",
               "next_sum", "next_dealer", "next_ace", "terminal"]
CHECKPOINTS = (100, 1000, 10000)


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def as_obs(raw):
    """Gymnasium observation -> (player_sum, dealer_showing, usable_ace) of plain ints."""
    return (int(raw[0]), int(raw[1]), int(raw[2]))


class Runner:
    """Plays games one after another. The environment is seeded at the first reset only."""

    def __init__(self, seed, limit=ACTION_LIMIT):
        self.env = make_env()
        self.seed = seed
        self.limit = limit
        self._first = True

    def play_game(self, choose_action, on_step=None):
        """Plays one game. Returns (transitions, final_reward, cutoff).

        transitions: list of dicts with obs, action, reward, raw_next, next (END when terminal),
        terminated. final_reward is None for a game cut off by the safety limit.
        """
        if self._first:
            raw, _ = self.env.reset(seed=self.seed)
            self._first = False
        else:
            raw, _ = self.env.reset()
        obs = as_obs(raw)
        transitions = []
        for _ in range(self.limit):
            action = int(choose_action(obs))
            raw_next, reward, terminated, truncated, _ = self.env.step(action)
            done = bool(terminated or truncated)
            raw_next = as_obs(raw_next)
            nxt = END if done else raw_next
            t = {"obs": obs, "action": action, "reward": float(reward), "raw_next": raw_next,
                 "next": nxt, "terminated": done}
            transitions.append(t)
            if on_step is not None:
                on_step(obs, action, float(reward), nxt)
            if done:
                return transitions, float(reward), False
            obs = raw_next
        return transitions, None, True        # cut off: not a win, loss, draw or complete return

    def close(self):
        self.env.close()


# --------------------------------------------------------------------------
# Fixed-policy games: collect, save, load
# --------------------------------------------------------------------------
def collect_fixed_games(seed, games, path, limit=ACTION_LIMIT):
    """Plays `games` games with hit-below-20 and writes the transition log. Returns cut-off count."""
    runner = Runner(seed, limit)
    cutoffs = 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(GAME_FIELDS)
        for g in range(1, games + 1):
            transitions, _, cutoff = runner.play_game(fixed_policy_action)
            if cutoff:
                cutoffs += 1
                continue
            for step, t in enumerate(transitions, 1):
                w.writerow([seed, g, step, *t["obs"], t["action"], t["reward"],
                            *t["raw_next"], int(t["terminated"])])
    runner.close()
    return cutoffs


def load_logged_games(path):
    """Reads the saved log. Terminal transitions get next state END for the learners."""
    games = []
    last = None
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = int(row["game"])
            terminal = row["terminal"] == "1"
            t = {"obs": (int(row["obs_sum"]), int(row["obs_dealer"]), int(row["obs_ace"])),
                 "action": int(row["action"]), "reward": float(row["reward"]),
                 "next": END if terminal else
                 (int(row["next_sum"]), int(row["next_dealer"]), int(row["next_ace"])),
                 "terminated": terminal}
            if g != last:
                games.append([])
                last = g
            games[-1].append(t)
    return games


def learn_fixed_policy(games, checkpoints=CHECKPOINTS, tolerance=1e-6, max_sweeps=10000):
    """Feeds the same games, in order, to model-based evaluation, Monte Carlo and TD(0).

    Returns {checkpoint: snapshot} where snapshot holds each method's estimates.
    """
    model = ModelBased()
    mc = MonteCarlo()
    td = TD0(0.1, 1.0)
    snapshots = {}
    for n, game in enumerate(games, 1):
        for t in game:
            model.observe(t["obs"], t["action"], t["next"], t["reward"])
            td.update(t["obs"], t["reward"], t["next"])
        mc.process_game([(t["obs"], t["reward"]) for t in game])
        if n in checkpoints:
            result = model.evaluate(fixed_policy_action, tolerance, max_sweeps)
            states = sorted(model.states)
            snap = {"games": n, "model": {}, "mc": {}, "td": {},
                    "model_info": {"sweeps": result.sweeps, "converged": result.converged,
                                   "final_delta": result.final_delta,
                                   "n_states": len(states),
                                   "n_unobserved": len(states) - len(result.observed),
                                   "n_affected": len(result.affected)}}
            for s in states:
                visits = model.n_sa.get((s, fixed_policy_action(s)), 0)
                if s in result.observed:
                    status = "affected_by_missing_successor" if s in result.affected else "estimate"
                    snap["model"][s] = (result.values[s], visits, status)
                else:
                    snap["model"][s] = (None, 0, "missing")
            for s in sorted(mc.count):
                snap["mc"][s] = (mc.mean(s), mc.count[s], "estimate")
            for s in sorted(td.visits):
                snap["td"][s] = (td.value(s), td.visits[s], "estimate")
            snapshots[n] = snap
    return snapshots


# --------------------------------------------------------------------------
# Q-learning: training and frozen-table evaluation
# --------------------------------------------------------------------------
def train_q(seed, epsilon, games=50000, alpha=0.1, gamma=1.0, limit=ACTION_LIMIT):
    """Trains a fresh Q-table with epsilon-greedy exploration. Returns (learner, per-game rewards, cutoffs)."""
    runner = Runner(seed, limit)
    learner = QLearner(alpha, gamma)
    rng = np.random.default_rng([seed, 1])          # seeded action generator

    def choose(obs):
        if epsilon > 0 and rng.random() < epsilon:
            return int(rng.integers(2))             # uniform between stick and hit
        return learner.greedy_action(obs, rng)      # greedy; ties broken with the same generator

    def on_step(obs, action, reward, nxt):
        learner.update(obs, action, reward, nxt)

    rewards = []
    cutoffs = 0
    for _ in range(games):
        _, final, cutoff = runner.play_game(choose, on_step)
        if cutoff:
            cutoffs += 1
        rewards.append(final)
    runner.close()
    return learner, rewards, cutoffs


def block_means(rewards, block=1000):
    """Mean reward per block of `block` games; cut-off games are excluded and counted."""
    rows = []
    for start in range(0, len(rewards), block):
        part = rewards[start:start + block]
        done = [r for r in part if r is not None]
        rows.append({"block": start // block + 1, "first_game": start + 1,
                     "last_game": start + len(part), "games_counted": len(done),
                     "cutoffs": len(part) - len(done),
                     "mean_reward": float(np.mean(done)) if done else float("nan")})
    return rows


def evaluate_policy(choose_action, eval_seed, games=10000, limit=ACTION_LIMIT):
    """Plays `games` games without learning. Restarts the environment with eval_seed."""
    runner = Runner(eval_seed, limit)
    wins = losses = draws = cutoffs = 0
    total = 0.0
    for _ in range(games):
        _, final, cutoff = runner.play_game(choose_action)
        if cutoff:
            cutoffs += 1
        elif final > 0:
            wins += 1
            total += final
        elif final < 0:
            losses += 1
            total += final
        else:
            draws += 1
    runner.close()
    completed = wins + losses + draws
    return {"games": games, "completed": completed, "wins": wins, "losses": losses,
            "draws": draws, "cutoffs": cutoffs,
            "mean_reward": total / completed if completed else float("nan")}


def evaluate_frozen_q(learner, eval_seed, games=10000, limit=ACTION_LIMIT):
    """Greedy play with a frozen table: no exploration, no updates. Exact ties use a seeded generator."""
    rng = np.random.default_rng([eval_seed, 2])
    ties = {"decisions": 0}

    def choose(obs):
        if learner.is_tie(obs):
            ties["decisions"] += 1
        return learner.greedy_action(obs, rng)

    result = evaluate_policy(choose, eval_seed, games, limit)
    result["tie_decisions"] = ties["decisions"]
    return result


def evaluate_baseline(eval_seed, games=10000, limit=ACTION_LIMIT):
    result = evaluate_policy(fixed_policy_action, eval_seed, games, limit)
    result["tie_decisions"] = 0
    return result
