"""The four learning methods, written for HW7 without any RL library.

States are any hashable objects (labels 'A'..'E' in the paper replay,
(player_sum, dealer_showing, usable_ace) tuples in the simulations).
END is the terminal marker: it is never a playable state and has value 0.

Actions follow Gymnasium: 0 = stick, 1 = hit.
"""

from collections import defaultdict
from dataclasses import dataclass, field

END = "END"
STICK, HIT = 0, 1
ACTION_NAMES = {STICK: "stick", HIT: "hit"}


def fixed_policy_action(state):
    """Baseline policy: hit below 20, stick at 20 or 21.

    `state` is (player_sum, dealer_showing, usable_ace).
    """
    return HIT if state[0] < 20 else STICK


# --------------------------------------------------------------------------
# Model-based learning
# --------------------------------------------------------------------------
@dataclass
class EvaluationResult:
    values: dict
    history: list            # history[k] = values after k sweeps (history[0] = V0)
    sweeps: int
    converged: object        # True / False, or None when a fixed sweep count was requested
    final_delta: float
    observed: set            # states whose (state, policy action) pair was observed
    affected: set = field(default_factory=set)  # observed states that depend on a missing successor


class ModelBased:
    """Counts outcomes, estimates T and mean R, evaluates a fixed policy."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.n_sa = {}
        self.n_sas = {}
        self.r_sum = {}
        self.successors = {}   # (s, a) -> list of s' in first-seen order
        self.states = []       # non-terminal states in first-seen order
        self._state_set = set()

    def _add_state(self, s):
        if s != END and s not in self._state_set:
            self._state_set.add(s)
            self.states.append(s)

    def observe(self, s, a, s2, r):
        self._add_state(s)
        self._add_state(s2)
        self.n_sa[(s, a)] = self.n_sa.get((s, a), 0) + 1
        key = (s, a, s2)
        if key not in self.n_sas:
            self.successors.setdefault((s, a), []).append(s2)
        self.n_sas[key] = self.n_sas.get(key, 0) + 1
        self.r_sum[key] = self.r_sum.get(key, 0.0) + r

    def probability(self, s, a, s2):
        return self.n_sas[(s, a, s2)] / self.n_sa[(s, a)]

    def mean_reward(self, s, a, s2):
        return self.r_sum[(s, a, s2)] / self.n_sas[(s, a, s2)]

    def triples(self):
        return list(self.n_sas.keys())

    def evaluate(self, policy, tolerance=1e-6, max_sweeps=10000, fixed_sweeps=None):
        """Synchronous policy evaluation on the learned model (no max over actions).

        If `fixed_sweeps` is given, exactly that many sweeps are done (paper replay).
        Otherwise sweeps stop when the largest change is below `tolerance` or after
        `max_sweeps` (then converged=False is reported).
        States whose (state, policy action) pair was never observed have no
        estimate: their value stays at the initial 0 and they are listed as
        not observed.
        """
        states = list(self.states)
        model = {}
        observed = set()
        for s in states:
            a = policy(s)
            if self.n_sa.get((s, a), 0) > 0:
                observed.add(s)
                model[s] = [(s2, self.probability(s, a, s2), self.mean_reward(s, a, s2))
                            for s2 in self.successors[(s, a)]]
        values = {s: 0.0 for s in states}
        history = [dict(values)]
        limit = fixed_sweeps if fixed_sweeps is not None else max_sweeps
        converged = None if fixed_sweeps is not None else False
        delta = float("inf")
        sweeps = 0
        for k in range(1, limit + 1):
            new = {}
            for s in states:
                if s in model:
                    total = 0.0
                    for s2, t, r in model[s]:
                        nxt = 0.0 if s2 == END else values[s2]
                        total += t * (r + self.gamma * nxt)
                    new[s] = total
                else:
                    new[s] = 0.0
            delta = max((abs(new[s] - values[s]) for s in states), default=0.0)
            values = new
            history.append(dict(values))
            sweeps = k
            if fixed_sweeps is None and delta < tolerance:
                converged = True
                break
        affected = set()
        changed = True
        while changed:
            changed = False
            for s in observed:
                if s in affected:
                    continue
                for s2, _, _ in model[s]:
                    if s2 != END and (s2 not in observed or s2 in affected):
                        affected.add(s)
                        changed = True
                        break
        return EvaluationResult(values, history, sweeps, converged, delta, observed, affected)


# --------------------------------------------------------------------------
# Direct evaluation: every-visit Monte Carlo
# --------------------------------------------------------------------------
class MonteCarlo:
    """Every-visit Monte Carlo: average of the returns that followed each visit."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.total = {}
        self.count = {}

    def process_game(self, steps):
        """`steps` is the list of (state, reward) of one complete game, in order.

        Returns [(step_number, state, return)] for every non-terminal visit.
        """
        g = 0.0
        out = []
        for i in range(len(steps) - 1, -1, -1):
            s, r = steps[i]
            g = r + self.gamma * g
            out.append((i + 1, s, g))
        out.reverse()
        for _, s, g in out:
            self.total[s] = self.total.get(s, 0.0) + g
            self.count[s] = self.count.get(s, 0) + 1
        return out

    def mean(self, s):
        return self.total[s] / self.count[s]


# --------------------------------------------------------------------------
# TD(0)
# --------------------------------------------------------------------------
class TD0:
    """TD(0) value estimates for a supplied policy."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.v = {}
        self.visits = {}

    def value(self, s):
        return 0.0 if s == END else self.v.get(s, 0.0)

    def update(self, s, r, s2):
        old = self.value(s)
        nxt = self.value(s2)               # END -> 0 (terminal continuation is zero)
        target = r + self.gamma * nxt
        new = old + self.alpha * (target - old)
        self.v[s] = new
        self.visits[s] = self.visits.get(s, 0) + 1
        return {"old": old, "reward": r, "next_value": nxt, "target": target, "new": new}


# --------------------------------------------------------------------------
# Q-learning
# --------------------------------------------------------------------------
class QLearner:
    """Tabular Q-learning. Unvisited entries are 0 and count as 0 in the max."""

    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha = alpha
        self.gamma = gamma
        self.q = {}
        self.visits = {}

    def value(self, s, a):
        return self.q.get((s, a), 0.0)

    def max_value(self, s):
        if s == END:
            return 0.0
        return max(self.value(s, STICK), self.value(s, HIT))

    def is_tie(self, s):
        return self.value(s, STICK) == self.value(s, HIT)

    def greedy_action(self, s, rng):
        """Greedy action; exact ties are broken with the supplied seeded generator."""
        q_stick, q_hit = self.value(s, STICK), self.value(s, HIT)
        if q_stick == q_hit:
            return int(rng.integers(2))
        return HIT if q_hit > q_stick else STICK

    def update(self, s, a, r, s2):
        old = self.value(s, a)
        nxt = self.max_value(s2)           # max over BOTH actions, unvisited ones are 0
        target = r + self.gamma * nxt
        new = old + self.alpha * (target - old)
        self.q[(s, a)] = new
        self.visits[(s, a)] = self.visits.get((s, a), 0) + 1
        return {"old": old, "reward": r, "next_max": nxt, "target": target, "new": new}
