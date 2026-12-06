"""Part D: simulated Blackjack games.

    python run_part_d.py                  # everything (fixed-policy estimates + Q-learning)
    python run_part_d.py --stage fixed    # only the fixed-policy value estimates
    python run_part_d.py --stage qlearn   # only Q-learning, evaluation and plots

Outputs go to outputs/ (fixed-policy/, q-learning/, plots/, environment.txt).
"""

import argparse
import os
import time

from blackjack_rl import reports
from blackjack_rl.simulate import (CHECKPOINTS, collect_fixed_games, block_means,
                                   evaluate_baseline, evaluate_frozen_q, learn_fixed_policy,
                                   load_logged_games, train_q)

ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS = (11, 22, 33)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
EPSILONS = (0.2, 0.0)


def run_fixed(out_dir, games=10000):
    fixed_dir = os.path.join(out_dir, "fixed-policy")
    summary = {}
    for seed in SEEDS:
        t0 = time.time()
        log_path = os.path.join(fixed_dir, f"games_seed{seed}.csv")
        cutoffs = collect_fixed_games(seed, games, log_path)
        saved = load_logged_games(log_path)          # learners read the saved games, in order
        snapshots = learn_fixed_policy(saved, tuple(c for c in CHECKPOINTS if c <= games))
        reports.write_fixed_policy_outputs(fixed_dir, seed, snapshots)
        summary[seed] = {"games_requested": games, "games_saved": len(saved), "cutoffs": cutoffs,
                         "model": {n: s["model_info"] for n, s in snapshots.items()}}
        print(f"[fixed] seed {seed}: {len(saved)} games saved, {cutoffs} cut off, "
              f"model sweeps at checkpoints "
              f"{[(n, s['model_info']['sweeps'], s['model_info']['converged']) for n, s in snapshots.items()]} "
              f"({time.time() - t0:.1f}s)")
    reports.write_json(os.path.join(fixed_dir, "summary_fixed.json"), summary)


def run_qlearning(out_dir, train_games=50000, eval_games=10000):
    q_dir = os.path.join(out_dir, "q-learning")
    plot_dir = os.path.join(out_dir, "plots")
    curves = {}
    results = []
    train_cutoffs = {}
    for seed in SEEDS:
        eval_seed = EVAL_SEEDS[seed]
        baseline = evaluate_baseline(eval_seed, eval_games)
        results.append({"seed": seed, "eval_seed": eval_seed, "policy": "baseline", **baseline})
        for eps in EPSILONS:
            t0 = time.time()
            learner, rewards, cutoffs = train_q(seed, eps, train_games)
            blocks = block_means(rewards, 1000)
            curves[(seed, eps)] = blocks
            train_cutoffs[f"seed{seed}_eps{eps:g}"] = cutoffs
            reports.write_q_outputs(q_dir, seed, eps, learner, blocks, cutoffs)
            ev = evaluate_frozen_q(learner, eval_seed, eval_games)
            results.append({"seed": seed, "eval_seed": eval_seed,
                            "policy": f"Q-learning epsilon {eps:g}", **ev})
            print(f"[q] seed {seed} eps {eps:g}: train cutoffs {cutoffs}, "
                  f"eval mean {ev['mean_reward']:.4f} (baseline {baseline['mean_reward']:.4f}), "
                  f"{time.time() - t0:.1f}s")
    reports.write_evaluation(q_dir, results)
    reports.write_json(os.path.join(q_dir, "summary_q.json"),
                       {"train_cutoffs": train_cutoffs, "evaluation": results})
    reports.plot_training(os.path.join(plot_dir, "training_mean_reward_blocks.png"),
                          curves, results, SEEDS)
    reports.plot_evaluation(os.path.join(plot_dir, "evaluation_mean_reward.png"), results, SEEDS)


def main():
    parser = argparse.ArgumentParser(description="HW7 Part D: simulated Blackjack games")
    parser.add_argument("--stage", choices=["all", "fixed", "qlearn"], default="all")
    parser.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    args = parser.parse_args()
    reports.write_environment(os.path.join(args.out, "environment.txt"))
    if args.stage in ("all", "fixed"):
        run_fixed(args.out)
    if args.stage in ("all", "qlearn"):
        run_qlearning(args.out)


if __name__ == "__main__":
    main()
