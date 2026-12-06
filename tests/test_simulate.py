import os
import re

from blackjack_rl import simulate
from blackjack_rl.core import END, HIT, STICK, fixed_policy_action
from blackjack_rl.simulate import (Runner, block_means, collect_fixed_games, evaluate_baseline,
                                   evaluate_policy, learn_fixed_policy, load_logged_games, train_q)

PKG = os.path.dirname(simulate.__file__)


def test_learners_never_touch_hidden_state():
    for name in ("core.py", "simulate.py"):
        text = open(os.path.join(PKG, name), encoding="utf-8").read()
        assert not re.search(r"unwrapped|\.dealer|\.player\b|env\.[a-z_]*hand", text), name


def test_same_seed_gives_identical_logs(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    collect_fixed_games(11, 200, str(a))
    collect_fixed_games(11, 200, str(b))
    assert a.read_text() == b.read_text()
    c = tmp_path / "c.csv"
    collect_fixed_games(22, 200, str(c))
    assert a.read_text() != c.read_text()


def test_terminal_transitions_become_END_for_learners(tmp_path):
    p = tmp_path / "g.csv"
    collect_fixed_games(11, 300, str(p))
    games = load_logged_games(str(p))
    assert len(games) == 300
    for g in games:
        assert g[-1]["terminated"] and g[-1]["next"] == END
        assert all(t["next"] != END for t in g[:-1])
        assert g[-1]["reward"] in (-1.0, 0.0, 1.0)
        assert all(t["reward"] == 0.0 for t in g[:-1])      # nonterminal hit gives 0


def test_log_keeps_raw_observation_even_though_learner_gets_END(tmp_path):
    p = tmp_path / "g.csv"
    collect_fixed_games(11, 50, str(p))
    rows = p.read_text().splitlines()
    assert rows[0].startswith("seed,game,step,obs_sum")
    last = [r for r in rows[1:] if r.split(",")[-1] == "1"][0].split(",")
    assert last[8] != ""                                    # next_sum is logged


def test_safety_limit_cutoff_is_not_a_win_loss_or_draw():
    runner = Runner(11, limit=1)
    seen_cutoff = False
    for _ in range(50):
        _, final, cutoff = runner.play_game(lambda obs: HIT)   # one hit rarely ends the game
        if cutoff:
            seen_cutoff = True
            assert final is None
    assert seen_cutoff
    result = evaluate_policy(lambda obs: HIT, 11, games=200, limit=1)
    assert result["cutoffs"] > 0
    assert result["wins"] + result["losses"] + result["draws"] + result["cutoffs"] == 200
    assert result["completed"] == result["wins"] + result["losses"] + result["draws"]


def test_block_means_exclude_cutoffs():
    rows = block_means([1.0, None, -1.0, 1.0], block=2)
    assert rows[0]["games_counted"] == 1 and rows[0]["cutoffs"] == 1 and rows[0]["mean_reward"] == 1.0
    assert rows[1]["mean_reward"] == 0.0


def test_fixed_policy_learning_snapshots_and_convergence(tmp_path):
    p = tmp_path / "g.csv"
    collect_fixed_games(33, 1000, str(p))
    snaps = learn_fixed_policy(load_logged_games(str(p)), (100, 1000))
    assert set(snaps) == {100, 1000}
    for snap in snaps.values():
        assert snap["model_info"]["converged"] is True
        assert snap["model_info"]["n_unobserved"] == 0
    # states where the policy sticks end the game at once, so the learned model's value
    # is exactly the mean reward, i.e. the Monte Carlo mean on the same data
    checked = 0
    for s, (v, n, status) in snaps[1000]["model"].items():
        if s[0] >= 20:
            assert abs(v - snaps[1000]["mc"][s][0]) < 1e-12
            checked += 1
    assert checked > 5


def test_training_is_reproducible_and_counts_visits():
    l1, r1, c1 = train_q(11, 0.2, games=300)
    l2, r2, c2 = train_q(11, 0.2, games=300)
    assert r1 == r2 and l1.q == l2.q and c1 == 0
    assert sum(l1.visits.values()) >= 300
    l3, r3, _ = train_q(11, 0.0, games=300)
    assert r3 != r1


def test_evaluation_restarts_same_seed_for_each_policy():
    a = evaluate_baseline(1011, 500)
    b = evaluate_baseline(1011, 500)
    assert a == b and a["wins"] + a["losses"] + a["draws"] == 500
    assert a["mean_reward"] == (a["wins"] - a["losses"]) / 500


def test_online_learner_gets_END_on_terminal_step_only():
    runner = Runner(11)
    seen = []
    for _ in range(100):
        seen.clear()
        runner.play_game(fixed_policy_action, lambda obs, a, r, nxt: seen.append(nxt))
        assert seen[-1] == END
        assert all(n != END for n in seen[:-1])
