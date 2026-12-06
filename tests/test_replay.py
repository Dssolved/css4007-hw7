import os

from blackjack_rl.replay import compare_with_paper, load_games, run_replay

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def test_replay_matches_every_paper_value(tmp_path):
    program, rows = run_replay(DATA, str(tmp_path), echo=None)
    assert len(rows) > 90
    assert all(r["status"] == "match" for r in rows), [r for r in rows if r["status"] != "match"]
    for name in ["replay_output.txt", "paper_vs_program.csv", "paper_vs_program.md",
                 "td_updates.csv", "q_updates.csv", "final_tables.csv"]:
        assert (tmp_path / name).exists()


def test_comparison_detects_a_wrong_program_value(tmp_path):
    program, _ = run_replay(DATA, str(tmp_path), echo=None)
    key = ("TD(0)", "V(A)", "final after pass 2")
    program[key] += 1e-3
    bad = [r for r in compare_with_paper(program) if r["status"] != "match"]
    assert len(bad) == 1 and bad[0]["item"] == "V(A)"


def test_supplied_histories_are_loaded_unchanged():
    games = load_games(os.path.join(DATA, "paper-games.csv"))
    assert [len(g) for g in games] == [2, 1, 3, 2]
    assert games[0][1]["next_state"] == "END" and games[0][1]["reward"] == 1.0
