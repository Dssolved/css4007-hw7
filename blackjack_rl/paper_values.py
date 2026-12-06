"""Results from my handwritten paper calculations (Part B), transcribed as written.

This file is a copy of what is on the scanned sheets paper/01.jpg ... paper/06.jpg.
If a number on your sheet differs (for example because you corrected it), change it
HERE so that the paper-versus-program table compares the program with your paper.
Fractions are written as strings ("-1/3").
"""

STATES = ["A", "B", "C", "D", "E"]

# (method, item, where, paper value)
PAPER = []


def _add(method, item, where, value):
    PAPER.append((method, item, where, str(value)))


# --- Model-based: counts, probabilities, mean rewards ---------------------
for item, v in [("n(A,hit)", 3), ("n(B,stick)", 2), ("n(C,hit)", 1),
                ("n(D,hit)", 1), ("n(E,stick)", 1)]:
    _add("model-based", item, "counts", v)
for item, v in [("T(A,hit,B)", "2/3"), ("T(A,hit,END)", "1/3"), ("T(B,stick,END)", 1),
                ("T(C,hit,D)", 1), ("T(D,hit,E)", 1), ("T(E,stick,END)", 1)]:
    _add("model-based", item, "learned model", v)
for item, v in [("R(A,hit,B)", 0), ("R(A,hit,END)", -1), ("R(B,stick,END)", 0),
                ("R(C,hit,D)", 0), ("R(D,hit,E)", 0), ("R(E,stick,END)", 0)]:
    _add("model-based", item, "learned model", v)
for sweep, vals in [(1, ["-1/3", 0, 0, 0, 0]), (2, ["-1/3", 0, 0, 0, 0])]:
    for s, v in zip(STATES, vals):
        _add("model-based", f"V({s})", f"sweep {sweep}", v)

# --- Every-visit Monte Carlo ----------------------------------------------
for where, s, v in [("game 1 step 1", "A", 1), ("game 1 step 2", "B", 1),
                    ("game 2 step 1", "A", -1), ("game 3 step 1", "C", 0),
                    ("game 3 step 2", "D", 0), ("game 3 step 3", "E", 0),
                    ("game 4 step 1", "A", -1), ("game 4 step 2", "B", -1)]:
    _add("Monte Carlo", f"G({s})", where, v)
for s, n, m in [("A", 3, "-1/3"), ("B", 2, 0), ("C", 1, 0), ("D", 1, 0), ("E", 1, 0)]:
    _add("Monte Carlo", f"n({s})", "after 4 games", n)
    _add("Monte Carlo", f"mean({s})", "after 4 games", m)

# --- TD(0): new value after each of the 16 updates -------------------------
TD_STEPS = [("1", "1", "A"), ("1", "2", "B"), ("2", "1", "A"), ("3", "1", "C"),
            ("3", "2", "D"), ("3", "3", "E"), ("4", "1", "A"), ("4", "2", "B")]
TD_NEW = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
          -0.073, 0.091, -0.1657, 0, 0, 0, -0.14003, -0.0181]
for k, new in enumerate(TD_NEW):
    game, step, s = TD_STEPS[k % 8]
    _add("TD(0)", f"V({s}) new", f"pass {k // 8 + 1} update {k + 1} (game {game} step {step})", new)
for s, v in zip(STATES, [-0.14003, -0.0181, 0, 0, 0]):
    _add("TD(0)", f"V({s})", "final after pass 2", v)

# --- Q-learning: new Q after each of the 16 updates ------------------------
Q_STEPS = [("1", "1", "A", "hit"), ("1", "2", "B", "stick"), ("2", "1", "A", "hit"),
           ("3", "1", "C", "hit"), ("3", "2", "D", "hit"), ("3", "3", "E", "stick"),
           ("4", "1", "A", "hit"), ("4", "2", "B", "stick")]
Q_NEW = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
         -0.072, 0.091, -0.1648, 0, 0, 0, -0.13922, -0.0181]
for k, new in enumerate(Q_NEW):
    game, step, s, a = Q_STEPS[k % 8]
    _add("Q-learning", f"Q({s},{a}) new", f"pass {k // 8 + 1} update {k + 1} (game {game} step {step})", new)
for s, qh, qs, g in [("A", -0.13922, 0, "stick"), ("B", 0, -0.0181, "hit"),
                     ("C", 0, 0, "tie"), ("D", 0, 0, "tie"), ("E", 0, 0, "tie")]:
    _add("Q-learning", f"Q({s},hit)", "final after pass 2", qh)
    _add("Q-learning", f"Q({s},stick)", "final after pass 2", qs)
    _add("Q-learning", f"greedy({s})", "final after pass 2", g)
