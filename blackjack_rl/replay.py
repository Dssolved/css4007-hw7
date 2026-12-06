"""Part C: reproduce the paper calculations from the supplied histories.

Loads exactly data/paper-games.csv (labels in data/states.csv), runs the four
methods with the paper's parameters and compares every result with the
handwritten paper values in paper_values.py.
"""

import csv
import os
import platform
from fractions import Fraction

from .core import (ACTION_NAMES, END, HIT, STICK, ModelBased, MonteCarlo, QLearner,
                   TD0, fixed_policy_action)
from .paper_values import PAPER, STATES

ALPHA = 0.1
GAMMA = 1.0
MATCH_TOLERANCE = 1e-9


def load_states(path):
    states = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            states[row["label"]] = (int(row["player_sum"]), int(row["dealer_showing"]),
                                    int(row["usable_ace"]))
    return states


def load_games(path):
    """Returns a list of games; each game is a list of transition dicts, in file order."""
    games = {}
    order = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = int(row["game"])
            if g not in games:
                games[g] = []
                order.append(g)
            terminated = row["terminated"].strip().lower() == "true"
            nxt = row["next_state"]
            if terminated != (nxt == END):
                raise ValueError(f"game {g} step {row['step']}: terminated flag and END disagree")
            games[g].append({"game": g, "step": int(row["step"]), "state": row["state"],
                             "action": int(row["action"]), "next_state": nxt,
                             "reward": float(row["reward"]), "terminated": terminated})
    for g in order:
        games[g].sort(key=lambda t: t["step"])
    return [games[g] for g in order]


def fmt(x):
    if isinstance(x, str):
        return x
    return f"{x:.12g}"


def parse_paper_number(text):
    return float(Fraction(text))


def run_replay(data_dir, out_dir, echo=print):
    os.makedirs(out_dir, exist_ok=True)
    lines = []

    def emit(text=""):
        lines.append(text)
        if echo:
            echo(text)

    states = load_states(os.path.join(data_dir, "states.csv"))
    games = load_games(os.path.join(data_dir, "paper-games.csv"))
    policy_table = {label: fixed_policy_action(obs) for label, obs in states.items()}
    policy = policy_table.__getitem__
    transitions = [t for g in games for t in g]
    program = {}   # (method, item, where) -> float or str

    emit("HW7 Part C: replay of the paper calculations")
    emit(f"Python {platform.python_version()}; alpha={ALPHA}, gamma={GAMMA}")
    emit(f"Input: {len(games)} games, {len(transitions)} transitions "
         "(data/paper-games.csv, labels from data/states.csv)")
    emit("Fixed policy (hit below 20, stick at 20/21): " +
         ", ".join(f"{s}->{ACTION_NAMES[policy(s)]}" for s in STATES))

    # ---------------- model-based ----------------
    emit("")
    emit("=" * 70)
    emit("MODEL-BASED LEARNING")
    model = ModelBased(GAMMA)
    for t in transitions:
        model.observe(t["state"], t["action"], t["next_state"], t["reward"])
    model_rows = []
    emit("Counts n(s,a):")
    for (s, a), n in model.n_sa.items():
        emit(f"  n({s},{ACTION_NAMES[a]}) = {n}")
        program[("model-based", f"n({s},{ACTION_NAMES[a]})", "counts")] = n
    emit("Learned model: n(s,a,s'), T = n(s,a,s')/n(s,a), R = mean reward")
    for (s, a, s2) in model.triples():
        n3 = model.n_sas[(s, a, s2)]
        t_val = model.probability(s, a, s2)
        r_val = model.mean_reward(s, a, s2)
        name = f"({s},{ACTION_NAMES[a]},{s2})"
        emit(f"  {name}: n={n3}, n(s,a)={model.n_sa[(s, a)]}, T={fmt(t_val)}, "
             f"R={fmt(model.r_sum[(s, a, s2)])}/{n3} = {fmt(r_val)}")
        program[("model-based", f"T{name}", "learned model")] = t_val
        program[("model-based", f"R{name}", "learned model")] = r_val
        model_rows.append([s, ACTION_NAMES[a], s2, model.n_sa[(s, a)], n3, repr(t_val), repr(r_val)])
    emit("Pairs not listed above were never observed (unobserved).")
    result = model.evaluate(policy, fixed_sweeps=2)
    sweep_rows = []
    for k in (1, 2):
        emit(f"Sweep {k} (uses only sweep {k - 1} values, no max):")
        for s in STATES:
            v = result.history[k][s]
            emit(f"  V{k}({s}) = {fmt(v)}")
            program[("model-based", f"V({s})", f"sweep {k}")] = v
            sweep_rows.append([k, s, repr(v)])
    _write_csv(out_dir, "model_counts.csv",
               ["state", "action", "next_state", "n(s,a)", "n(s,a,s')", "T", "R"], model_rows)
    _write_csv(out_dir, "model_sweeps.csv", ["sweep", "state", "value"], sweep_rows)

    # ---------------- Monte Carlo ----------------
    emit("")
    emit("=" * 70)
    emit("EVERY-VISIT MONTE CARLO (one pass over games 1-4)")
    mc = MonteCarlo(GAMMA)
    mc_rows = []
    for g in games:
        visits = mc.process_game([(t["state"], t["reward"]) for t in g])
        for step, s, ret in visits:
            emit(f"  game {g[0]['game']} step {step} state {s}: return = {fmt(ret)}")
            program[("Monte Carlo", f"G({s})", f"game {g[0]['game']} step {step}")] = ret
            mc_rows.append([g[0]["game"], step, s, repr(ret)])
    mc_summary = []
    emit("Averages:")
    for s in STATES:
        emit(f"  {s}: n = {mc.count[s]}, mean = {fmt(mc.mean(s))}")
        program[("Monte Carlo", f"n({s})", "after 4 games")] = mc.count[s]
        program[("Monte Carlo", f"mean({s})", "after 4 games")] = mc.mean(s)
        mc_summary.append([s, mc.count[s], repr(mc.mean(s))])
    _write_csv(out_dir, "monte_carlo_returns.csv", ["game", "step", "state", "return"], mc_rows)
    _write_csv(out_dir, "monte_carlo_summary.csv", ["state", "n", "mean"], mc_summary)

    # ---------------- TD(0) ----------------
    emit("")
    emit("=" * 70)
    emit("TD(0): two passes over games 1-4, values kept between games and passes")
    td = TD0(ALPHA, GAMMA)
    td_rows = []
    k = 0
    for p in (1, 2):
        for g in games:
            for t in g:
                k += 1
                u = td.update(t["state"], t["reward"], t["next_state"])
                where = f"pass {p} update {k} (game {t['game']} step {t['step']})"
                emit(f"  [{where}] V({t['state']}): old={fmt(u['old'])}, r={fmt(u['reward'])}, "
                     f"V({t['next_state']})={fmt(u['next_value'])}, target={fmt(u['target'])}, "
                     f"new={fmt(u['new'])}")
                program[("TD(0)", f"V({t['state']}) new", where)] = u["new"]
                td_rows.append([p, k, t["game"], t["step"], t["state"], repr(u["old"]),
                                repr(u["reward"]), t["next_state"], repr(u["next_value"]),
                                repr(u["target"]), repr(u["new"])])
    emit("Final TD(0) values after pass 2:")
    for s in STATES:
        emit(f"  V({s}) = {fmt(td.value(s))}")
        program[("TD(0)", f"V({s})", "final after pass 2")] = td.value(s)
    _write_csv(out_dir, "td_updates.csv",
               ["pass", "update", "game", "step", "state", "old", "reward", "next_state",
                "next_value", "target", "new"], td_rows)

    # ---------------- Q-learning ----------------
    emit("")
    emit("=" * 70)
    emit("Q-LEARNING: fresh zero table, two passes, max over BOTH actions at the successor")
    ql = QLearner(ALPHA, GAMMA)
    q_rows = []
    k = 0
    for p in (1, 2):
        for g in games:
            for t in g:
                k += 1
                a_name = ACTION_NAMES[t["action"]]
                u = ql.update(t["state"], t["action"], t["reward"], t["next_state"])
                where = f"pass {p} update {k} (game {t['game']} step {t['step']})"
                if t["next_state"] == END:
                    succ = "END -> 0"
                else:
                    ns = t["next_state"]
                    succ = (f"max(Q({ns},hit)={fmt(ql.value(ns, HIT))}, "
                            f"Q({ns},stick)={fmt(ql.value(ns, STICK))})")
                emit(f"  [{where}] Q({t['state']},{a_name}): old={fmt(u['old'])}, "
                     f"r={fmt(u['reward'])}, {succ} = {fmt(u['next_max'])}, "
                     f"target={fmt(u['target'])}, new={fmt(u['new'])}")
                program[("Q-learning", f"Q({t['state']},{a_name}) new", where)] = u["new"]
                q_rows.append([p, k, t["game"], t["step"], t["state"], a_name, repr(u["old"]),
                               repr(u["reward"]), t["next_state"], repr(u["next_max"]),
                               repr(u["target"]), repr(u["new"])])
    emit("Final Q-table after pass 2 (unvisited entries are the initial 0, not evidence):")
    final_rows = []
    for s in STATES:
        qh, qs = ql.value(s, HIT), ql.value(s, STICK)
        greedy = "tie" if qh == qs else ("hit" if qh > qs else "stick")
        emit(f"  {s}: Q(hit)={fmt(qh)}, Q(stick)={fmt(qs)}, greedy = {greedy}")
        program[("Q-learning", f"Q({s},hit)", "final after pass 2")] = qh
        program[("Q-learning", f"Q({s},stick)", "final after pass 2")] = qs
        program[("Q-learning", f"greedy({s})", "final after pass 2")] = greedy
        final_rows.append([s, repr(qh), repr(qs), greedy,
                           repr(model_value(result, s)), repr(mc.mean(s)), repr(td.value(s))])
    _write_csv(out_dir, "q_updates.csv",
               ["pass", "update", "game", "step", "state", "action", "old", "reward",
                "next_state", "max_next_q", "target", "new"], q_rows)
    _write_csv(out_dir, "final_tables.csv",
               ["state", "Q(hit)", "Q(stick)", "greedy", "model V2", "MC mean", "TD(0) V"],
               final_rows)

    # ---------------- paper versus program ----------------
    emit("")
    emit("=" * 70)
    emit("PAPER VERSUS PROGRAM")
    comparison = compare_with_paper(program)
    n_bad = 0
    for row in comparison:
        if row["status"] != "match":
            n_bad += 1
            emit(f"  DIFFERENCE: {row['method']} | {row['item']} | {row['where']}: "
                 f"paper={row['paper']}, program={row['program']}, diff={row['difference']}")
    emit(f"Compared {len(comparison)} paper results: {len(comparison) - n_bad} match "
         f"(tolerance {MATCH_TOLERANCE:g}), {n_bad} differ.")

    _write_csv(out_dir, "paper_vs_program.csv",
               ["method", "state / state-action", "sweep / pass / update", "paper result",
                "program result", "difference", "status"],
               [[r["method"], r["item"], r["where"], r["paper"], r["program"],
                 r["difference"], r["status"]] for r in comparison])
    with open(os.path.join(out_dir, "paper_vs_program.md"), "w", encoding="utf-8") as f:
        f.write("| Method | State / action | Sweep / pass / update | Paper result | "
                "Program result | Difference | Status |\n")
        f.write("| --- | --- | --- | ---: | ---: | ---: | --- |\n")
        for r in comparison:
            f.write(f"| {r['method']} | {r['item']} | {r['where']} | {r['paper']} | "
                    f"{r['program']} | {r['difference']} | {r['status']} |\n")
    with open(os.path.join(out_dir, "replay_output.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return program, comparison


def model_value(result, s):
    return result.history[2][s]


def compare_with_paper(program):
    rows = []
    for method, item, where, paper_text in PAPER:
        key = (method, item, where)
        if key not in program:
            raise KeyError(f"program has no result for {key}")
        got = program[key]
        if isinstance(got, str):
            ok = got == paper_text
            rows.append({"method": method, "item": item, "where": where, "paper": paper_text,
                         "program": got, "difference": "-", "status": "match" if ok else "DIFFERS"})
        else:
            paper_val = parse_paper_number(paper_text)
            diff = got - paper_val
            ok = abs(diff) < MATCH_TOLERANCE
            rows.append({"method": method, "item": item, "where": where,
                         "paper": fmt(paper_val), "program": fmt(got),
                         "difference": f"{diff:.3e}", "status": "match" if ok else "DIFFERS"})
    return rows


def _write_csv(out_dir, name, header, rows):
    with open(os.path.join(out_dir, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
