import numpy as np

from blackjack_rl.core import (END, HIT, STICK, ModelBased, MonteCarlo, QLearner, TD0,
                               fixed_policy_action)


def test_fixed_policy_hits_below_20_sticks_at_20_and_21():
    assert fixed_policy_action((19, 5, 0)) == HIT
    assert fixed_policy_action((20, 5, 0)) == STICK
    assert fixed_policy_action((21, 5, 1)) == STICK
    assert fixed_policy_action((12, 5, 1)) == HIT


def test_model_based_two_sweeps_hand_example():
    m = ModelBased()
    m.observe("A", HIT, "B", 0)
    m.observe("B", STICK, END, 1)
    m.observe("A", HIT, END, -1)
    m.observe("A", HIT, "B", 0)
    m.observe("B", STICK, END, -1)
    policy = {"A": HIT, "B": STICK}.__getitem__
    r = m.evaluate(policy, fixed_sweeps=2)
    assert abs(r.history[1]["A"] + 1 / 3) < 1e-12
    assert abs(r.history[2]["A"] + 1 / 3) < 1e-12
    assert r.history[2]["B"] == 0
    assert r.converged is None


def test_model_based_reports_nonconvergence_and_convergence():
    m = ModelBased()
    for s, nxt in [("A", "B"), ("B", "C"), ("C", END)]:
        m.observe(s, HIT, nxt, 1 if nxt == END else 0)
    always_hit = lambda s: HIT
    short = m.evaluate(always_hit, tolerance=1e-9, max_sweeps=1)
    assert short.converged is False and short.sweeps == 1
    full = m.evaluate(always_hit, tolerance=1e-9, max_sweeps=100)
    assert full.converged is True
    assert full.values == {"A": 1.0, "B": 1.0, "C": 1.0}


def test_unobserved_pair_is_marked_and_dependents_are_flagged():
    m = ModelBased()
    m.observe("A", HIT, "B", 0)            # B appears only as a successor
    r = m.evaluate(lambda s: HIT)
    assert "A" in r.observed and "B" not in r.observed
    assert "A" in r.affected               # A depends on a state without an estimate


def test_monte_carlo_is_every_visit():
    mc = MonteCarlo()
    mc.process_game([("A", 0), ("A", 0), ("B", 1)])   # A visited twice in one game
    assert mc.count["A"] == 2 and mc.mean("A") == 1.0


def test_td_terminal_continuation_is_zero():
    td = TD0(0.1)
    td.v["B"] = 0.5
    u = td.update("B", 1.0, END)
    assert u["next_value"] == 0.0 and abs(u["new"] - (0.5 + 0.1 * (1.0 - 0.5))) < 1e-12


def test_q_learning_maximizes_over_both_actions_including_untried():
    q = QLearner(0.1)
    q.q[("B", STICK)] = -0.5               # hit at B untried -> 0 is the max
    u = q.update("A", HIT, 0.0, "B")
    assert u["next_max"] == 0.0
    q.q[("B", HIT)] = 0.3
    assert q.update("A", HIT, 0.0, "B")["next_max"] == 0.3


def test_q_terminal_continuation_is_zero():
    q = QLearner(0.1)
    q.q[("B", HIT)] = 5.0
    assert q.update("A", HIT, -1.0, END)["next_max"] == 0.0


def test_greedy_ties_use_the_seeded_generator():
    q = QLearner()
    a = [q.greedy_action("S", np.random.default_rng([1, 1])) for _ in range(5)]
    assert len(set(a)) == 1                           # same seed -> same choice
    rng = np.random.default_rng(0)
    picks = {q.greedy_action("S", rng) for _ in range(50)}
    assert picks == {STICK, HIT}                      # a tie really is random
    q.q[("S", HIT)] = 0.1
    assert q.greedy_action("S", rng) == HIT
