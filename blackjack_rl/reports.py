"""Writes the tables and plots for Part D."""

import csv
import json
import os
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .core import ACTION_NAMES, HIT, STICK  # noqa: E402

DEALER_CARDS = list(range(1, 11))
SUMS_NO_ACE = list(range(4, 22))
SUMS_ACE = list(range(12, 22))
METHOD_NAMES = {"model": "model-based", "mc": "Monte Carlo", "td": "TD(0)"}


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_environment(path):
    import gymnasium
    import matplotlib as mpl
    import numpy
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"python {platform.python_version()}\n")
        f.write(f"platform {platform.platform()}\n")
        f.write(f"gymnasium {gymnasium.__version__}\n")
        f.write(f"numpy {numpy.__version__}\n")
        f.write(f"matplotlib {mpl.__version__}\n")


# --------------------------------------------------------------------------
# Fixed-policy value estimates
# --------------------------------------------------------------------------
def write_fixed_policy_outputs(out_dir, seed, snapshots):
    """CSV with every estimate, Markdown grids for the last checkpoint, convergence rows."""
    rows = []
    for n, snap in sorted(snapshots.items()):
        for key in ("model", "mc", "td"):
            for (s, d, ace), (value, visits, status) in sorted(snap[key].items()):
                rows.append([seed, METHOD_NAMES[key], n, ace, s, d,
                             "" if value is None else repr(value), visits, status])
    write_csv(os.path.join(out_dir, f"values_seed{seed}.csv"),
              ["seed", "method", "games", "usable_ace", "player_sum", "dealer_showing",
               "estimate", "visits", "status"], rows)

    conv = []
    for n, snap in sorted(snapshots.items()):
        info = snap["model_info"]
        conv.append([seed, n, info["sweeps"], info["converged"], f"{info['final_delta']:.3e}",
                     info["n_states"], info["n_unobserved"], info["n_affected"]])
    write_csv(os.path.join(out_dir, f"model_convergence_seed{seed}.csv"),
              ["seed", "games", "sweeps", "converged", "final_max_change", "states_seen",
               "states_without_estimate", "states_affected_by_missing_successor"], conv)

    last = max(snapshots)
    with open(os.path.join(out_dir, f"value_tables_seed{seed}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Fixed policy (hit below 20), seed {seed}, estimates after {last} games\n\n")
        f.write("Rows: player sum. Columns: dealer showing card (1 = ace). "
                "`—` = no estimate (state never visited). Values rounded to 3 decimals here; "
                "the CSV keeps full precision.\n\n")
        for ace in (1, 0):
            f.write(f"## Visit counts, usable ace = {'yes' if ace else 'no'}\n\n")
            f.write(_grid(snapshots[last]["mc"], ace, value_index=1, fmt="{:d}"))
            f.write("\n")
        for key in ("model", "mc", "td"):
            for ace in (1, 0):
                f.write(f"## {METHOD_NAMES[key]} values, usable ace = {'yes' if ace else 'no'}\n\n")
                f.write(_grid(snapshots[last][key], ace, value_index=0, fmt="{:.3f}"))
                f.write("\n")
        f.write("## Model-based convergence\n\n")
        f.write("| games | sweeps | converged | final max change | states seen | without estimate | "
                "affected by missing successor |\n| --- | --- | --- | --- | --- | --- | --- |\n")
        for row in conv:
            f.write("| " + " | ".join(str(x) for x in row[1:]) + " |\n")

    return write_state_comparison(out_dir, seed, snapshots)


def _grid(table, ace, value_index, fmt):
    sums = SUMS_ACE if ace else SUMS_NO_ACE
    head = "| sum \\ dealer | " + " | ".join(str(d) for d in DEALER_CARDS) + " |\n"
    out = head + "| --- | " + " | ".join("---:" for _ in DEALER_CARDS) + " |\n"
    for s in sums:
        cells = []
        for d in DEALER_CARDS:
            entry = table.get((s, d, ace))
            value = None if entry is None else entry[value_index]
            cells.append("—" if value is None else fmt.format(value))
        out += f"| {s} | " + " | ".join(cells) + " |\n"
    return out


def write_state_comparison(out_dir, seed, snapshots, how_many=6):
    """Side-by-side estimates at frequently and rarely visited states, at every checkpoint."""
    last = max(snapshots)
    visits = {s: v[1] for s, v in snapshots[last]["mc"].items()}
    ordered = sorted(visits, key=lambda s: (-visits[s], s))
    frequent = ordered[:how_many]
    rare = sorted(visits, key=lambda s: (visits[s], s))[:how_many]
    rows = []
    for group, states in (("frequent", frequent), ("rare", rare)):
        for s in states:
            for n, snap in sorted(snapshots.items()):
                def get(key):
                    e = snap[key].get(s)
                    return "" if e is None or e[0] is None else repr(e[0])
                vis = snap["mc"].get(s)
                rows.append([seed, group, s[0], s[1], s[2], n, vis[1] if vis else 0,
                             get("model"), get("mc"), get("td")])
    write_csv(os.path.join(out_dir, f"state_comparison_seed{seed}.csv"),
              ["seed", "group", "player_sum", "dealer_showing", "usable_ace", "games", "visits",
               "model_based", "monte_carlo", "td0"], rows)
    return rows


# --------------------------------------------------------------------------
# Q-learning tables
# --------------------------------------------------------------------------
def q_state_rows(learner):
    states = sorted({s for (s, _) in learner.q} | {s for (s, _) in learner.visits})
    rows = []
    for s in states:
        qs, qh = learner.value(s, STICK), learner.value(s, HIT)
        ns, nh = learner.visits.get((s, STICK), 0), learner.visits.get((s, HIT), 0)
        rows.append((s, qs, qh, ns, nh))
    return rows


def policy_symbol(qs, qh, ns, nh):
    if ns + nh == 0:
        return "."
    if qs == qh:
        symbol = "="
    else:
        symbol = "H" if qh > qs else "S"
    if symbol in "HS" and (ns == 0 or nh == 0):
        symbol = symbol.lower()        # greedy choice rests on an untried action's initial 0
    return symbol


def write_q_outputs(out_dir, seed, epsilon, learner, block_rows, train_cutoffs):
    tag = f"seed{seed}_eps{epsilon:g}"
    rows = []
    symbols = {}
    for (s, d, ace), qs, qh, ns, nh in q_state_rows(learner):
        sym = policy_symbol(qs, qh, ns, nh)
        symbols[(s, d, ace)] = sym
        greedy = {"H": "hit", "S": "stick", "h": "hit", "s": "stick", "=": "tie", ".": "no data"}[sym]
        rows.append([seed, epsilon, ace, s, d, repr(qs), repr(qh), ns, nh, greedy])
    write_csv(os.path.join(out_dir, f"q_table_{tag}.csv"),
              ["seed", "epsilon", "usable_ace", "player_sum", "dealer_showing", "Q_stick", "Q_hit",
               "visits_stick", "visits_hit", "greedy"], rows)
    write_csv(os.path.join(out_dir, f"training_blocks_{tag}.csv"),
              ["block", "first_game", "last_game", "games_counted", "cutoffs", "mean_reward"],
              [[b["block"], b["first_game"], b["last_game"], b["games_counted"], b["cutoffs"],
                repr(b["mean_reward"])] for b in block_rows])
    with open(os.path.join(out_dir, f"policy_{tag}.md"), "w", encoding="utf-8") as f:
        f.write(f"# Greedy policy after training, seed {seed}, epsilon {epsilon:g}\n\n")
        f.write("Rows: player sum. Columns: dealer showing card (1 = ace).\n\n")
        f.write("`H` hit, `S` stick (both actions tried); `h`/`s` greedy choice rests on an "
                "untried action whose Q is still the initial 0; `=` exact tie; `.` state never visited.\n\n")
        f.write(f"Training cut-offs (safety limit): {train_cutoffs}\n\n")
        for ace in (1, 0):
            f.write(f"## Usable ace = {'yes' if ace else 'no'}\n\n")
            sums = SUMS_ACE if ace else SUMS_NO_ACE
            f.write("| sum \\ dealer | " + " | ".join(str(d) for d in DEALER_CARDS) + " |\n")
            f.write("| --- | " + " | ".join("---" for _ in DEALER_CARDS) + " |\n")
            for s in sums:
                f.write(f"| {s} | " + " | ".join(symbols.get((s, d, ace), ".")
                                                  for d in DEALER_CARDS) + " |\n")
            f.write("\n")


def write_evaluation(out_dir, results):
    """results: list of dicts with seed, eval_seed, policy, plus the evaluation counts."""
    header = ["training_seed", "policy", "evaluation_seed", "games", "wins", "losses", "draws",
              "cutoffs", "mean_reward", "tie_decisions", "difference_vs_baseline"]
    baseline = {r["seed"]: r["mean_reward"] for r in results if r["policy"] == "baseline"}
    rows = []
    for r in results:
        diff = "" if r["policy"] == "baseline" else repr(r["mean_reward"] - baseline[r["seed"]])
        rows.append([r["seed"], r["policy"], r["eval_seed"], r["games"], r["wins"], r["losses"],
                     r["draws"], r["cutoffs"], repr(r["mean_reward"]), r["tie_decisions"], diff])
    write_csv(os.path.join(out_dir, "evaluation_summary.csv"), header, rows)
    with open(os.path.join(out_dir, "evaluation_summary.md"), "w", encoding="utf-8") as f:
        f.write("| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | "
                "Cut-offs | Mean reward | Difference vs baseline |\n")
        f.write("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r, row in zip(results, rows):
            diff = "" if row[-1] == "" else f"{float(row[-1]):+.4f}"
            f.write(f"| {r['seed']} | {r['policy']} | {r['eval_seed']} | {r['wins']} | "
                    f"{r['losses']} | {r['draws']} | {r['cutoffs']} | {r['mean_reward']:.4f} | {diff} |\n")


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_training(out_path, curves, eval_results, seeds):
    """curves[(seed, eps)] = block rows. Training means are lines; evaluation means are dashed."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, len(seeds), figsize=(5.2 * len(seeds), 4.4), sharey=True)
    if len(seeds) == 1:
        axes = [axes]
    colors = {0.2: "tab:blue", 0.0: "tab:orange"}
    for ax, seed in zip(axes, seeds):
        for eps in (0.2, 0.0):
            blocks = curves[(seed, eps)]
            ax.plot([b["block"] for b in blocks], [b["mean_reward"] for b in blocks],
                    color=colors[eps], label=f"training, epsilon {eps:g}")
        for r in eval_results:
            if r["seed"] != seed:
                continue
            if r["policy"] == "baseline":
                ax.axhline(r["mean_reward"], color="gray", linestyle="--",
                           label="evaluation: hit-below-20 baseline")
            else:
                eps = float(r["policy"].split("epsilon ")[1])
                ax.axhline(r["mean_reward"], color=colors[eps], linestyle=":",
                           label=f"evaluation: frozen greedy, epsilon {eps:g}")
        ax.set_title(f"training seed {seed}")
        ax.set_xlabel("block of 1,000 training games")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean reward per game")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Q-learning: training mean reward per 1,000-game block (solid) "
                 "and frozen-table evaluation over 10,000 new games (dashed/dotted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_evaluation(out_path, eval_results, seeds):
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["baseline", "Q-learning epsilon 0.2", "Q-learning epsilon 0"]
    keys = ["baseline", "Q-learning epsilon 0.2", "Q-learning epsilon 0"]
    width = 0.25
    for i, key in enumerate(keys):
        vals = [next(r["mean_reward"] for r in eval_results if r["seed"] == s and r["policy"] == key)
                for s in seeds]
        ax.bar([j + (i - 1) * width for j in range(len(seeds))], vals, width, label=labels[i])
    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("mean reward per game (evaluation, 10,000 games)")
    ax.set_title("Evaluation of frozen policies (no learning, greedy)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
