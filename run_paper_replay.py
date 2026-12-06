"""One command for Part C:

    python run_paper_replay.py

Reads data/paper-games.csv and data/states.csv, prints every calculation and saves
the output in outputs/paper-replay/.
"""

import argparse
import os

from blackjack_rl.replay import run_replay

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="HW7 Part C: replay the paper calculations")
    parser.add_argument("--data", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out", default=os.path.join(ROOT, "outputs", "paper-replay"))
    args = parser.parse_args()
    run_replay(args.data, args.out)


if __name__ == "__main__":
    main()
