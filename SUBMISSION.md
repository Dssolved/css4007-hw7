# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic) as a coding and writing assistant.

- **Code and tests:** Claude wrote all the code in `blackjack_rl/`, `run_paper_replay.py`, `run_part_d.py` and the tests in `tests/`. Claude also wrote the first drafts of the explanations in this report.
- **Paper work (Parts A and B):** Claude solved the paper calculations first and gave me the text in a form that I could copy. I copied it by hand onto paper and took the photos myself. I then checked the numbers on my sheets with the program replay in Part C (97 of 97 values agree).
- **Runs:** I ran every command on my own computer. All logs in `outputs/` and all numbers in the tables below come from my own runs. Claude also ran the code in its own environment to test it and the numbers were the same, but those runs are not used as results.
- **Checks:** Claude recomputed the Monte Carlo and TD(0) estimates from my saved game logs with a separate script. The largest difference to my program output was 0.
- The commits made with Claude's help carry a `Co-Authored-By: Claude` line. The paper photos were committed before any learning code.

## Setup and reproduction

My environment (from `outputs/environment.txt`):

| Item | Version |
| --- | --- |
| OS | Windows 11 (10.0.26300) |
| Python | 3.13.5 |
| gymnasium | 1.4.0 |
| numpy | 2.5.5 |
| matplotlib | 3.11.2 |

`requirements.txt` lists the direct packages and `requirements-lock.txt` lists every installed package with its version. No GPU and no API key are needed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                   # tests
python run_paper_replay.py            # Part C -> outputs/paper-replay/
python run_part_d.py                  # Part D -> outputs/fixed-policy/, q-learning/, plots/
```

`python run_part_d.py --stage fixed` and `--stage qlearn` run the two halves of Part D alone. 

## The game in my own words

- **State.** The learner sees three numbers: my card sum, the one dealer card that is face up (1–10, an ace is 1) and a flag that says whether I hold a *usable ace*, that is, an ace that counts as 11 now. Another state, END, marks the end of the game. It is not a playable state and its value is 0.
- **Actions.** Two actions: stick (0) ends my turn, hit (1) draws a card.
- **Rewards.** A hit that does not end the game gives 0. When the game is over I get +1 for a win, −1 for a loss and 0 for a draw. Discount is 1.0, so the return of a game is just its final result.
- **Termination.** The game ends when I stick (the dealer then draws to at least 17 and the game is resolved) or when my sum goes over 21 (bust, reward −1).
- **Why the usable-ace flag must be in the state.** The same sum can mean very different situations. With a hard 17 (no usable ace) every card from 5 up busts me when I hit. With a soft 17 (ace + 6) I can never bust on the next hit, because the ace turns from 11 to 1. The next state also depends on the flag: a hand of 17 with a usable ace that draws a ten becomes 17 *without* a usable ace, so the sum is the same but the flag changes. Without the flag the same observation would have different futures, and one value per observation would be wrong. My data show it: under the baseline policy the average result from a soft 17 is −0.369 and from a hard 17 it is −0.685 (see the table in Part D).

## Part A — Count states and actions

Photos of my paper answers: `paper/01.jpg` (Blackjack, Durak), `paper/02.jpg` (tic-tac-toe, Nim), `paper/03.jpg` (comparison table). Formulas and reasoning are on the photos. Here is the typed summary.

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12–21, dealer 1–10, usable ace) | 10 × 10 × 2 = 200 entries; Q-table 200 × 2 = 400 | exact for this restricted table | 0 = stick, 1 = hit | 2 | dealer's hidden card |
| Durak | my 6 cards; candidate opponent hands | C(36,6) = 1,947,792; C(29,6) = 475,020 | parts of the state (components) | play a card, pick up, end attack (at most 38 labels) | opening: 6; defence example: 4 (A♣, 7♥, Q♥, pick up) | opponent hand, order of the stock |
| Tic-tac-toe | 3×3 board | 3⁹ = 19,683 | upper bound (encoding) | 9 squares | 5 in the example position | none |
| Nim (2,3,4) | pile sizes (and player to move) | 3 × 4 × 5 = 60; × 2 = 120 | upper bound (encoding) | (pile, number removed) | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | none |

- **Which games need an especially large Q-table:** Durak. It has a huge hidden state (hands, stock order, table) and many action labels. Tic-tac-toe and Nim are small.
- **Labels are not legal actions.** A label exists for every action that could ever be used, but in one position most of them are illegal: Durak 38 labels but 4 legal in the example, tic-tac-toe 9 labels but 5 legal, Nim 9 labels at the start but 3 at (0,1,2). The Q-table size follows the labels, and the legal count follows the position.
- **Blackjack count is partial.** It does not include sums below 12, the END marker, the dealer's hidden card or future cards. Example of two situations with the same observation (18, 6, no ace): my hand 10+8 with a hidden 10, and my hand 9+9 with a hidden 5. The learner must not see the hidden card: a real player cannot see it, so a policy that used it could not be used in real play.

## Part B — Paper calculations

Photos: `paper/04.jpg` (model-based, Monte Carlo), `paper/05.jpg` (TD(0)), `paper/06.jpg` (Q-learning). They were committed before any learning code. The original calculations, and any correction written beside them, are visible on the photos. The replay in Part C found no difference to the values on my sheets.

Short answers to the questions of Part B:

- **Why sample probabilities need not match true probabilities.** The model uses only four short games. A has three samples of "hit": two went to B and one to END, so the model says T(A,hit,B) = 2/3. In a real game a hit at 18 busts with probability 10/13 (every card except ace, 2 and 3 busts). With so few samples, the estimate has a large random error, and pairs that were not seen (for example stick at A) have no estimate at all.
- **Why the zero of an untried action is not evidence.** Zero is only the starting value of the table. Nobody has played "stick at A" or "hit at B", so nothing is known about them. The greedy choice at A (stick) and at B (hit) comes only from the fact that the tried actions became negative. At C, D and E both Q-values are 0, so the greedy action is a tie.
- **Why the four final tables differ.** Model-based and Monte Carlo give each sample the same weight (A: −1/3 in both). TD(0) and Q-learning move only 10% of the way to each target and saw every game just twice, so they depend on the order of the games and have not reached the averages (TD: A = −0.14003, B = −0.0181). TD(0) and the model/MC columns evaluate the fixed policy. Q-learning stores action values and takes a maximum over both actions, so it is about choosing actions.
- **What the replay does not test.** The prescribed replay uses the given games, so it checks the update rules but not action selection or exploration.

## Part C — Reproduce the calculations

Command: `python run_paper_replay.py`. The full printed output (counts, probabilities, rewards, both sweeps, every return, every TD and Q update, final tables) is in `outputs/paper-replay/replay_output.txt`. The same files as tables are in the other CSV files of that folder; `outputs/paper-replay/paper_vs_program.md` is the table below.

Result: the program was compared with 97 values from my paper. All 97 match. The largest absolute difference is 2.776e-17, which is floating-point rounding (the program keeps full precision, the paper has at most five decimals and every paper value is an exact decimal or a simple fraction).

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | ---: | ---: | ---: | --- |
| model-based | n(A,hit) | counts | 3 | 3 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | n(B,stick) | counts | 2 | 2 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | n(C,hit) | counts | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | n(D,hit) | counts | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | n(E,stick) | counts | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(A,hit,B) | learned model | 0.666666666667 | 0.666666666667 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(A,hit,END) | learned model | 0.333333333333 | 0.333333333333 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(B,stick,END) | learned model | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(C,hit,D) | learned model | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(D,hit,E) | learned model | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | T(E,stick,END) | learned model | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(A,hit,B) | learned model | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(A,hit,END) | learned model | -1 | -1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(B,stick,END) | learned model | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(C,hit,D) | learned model | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(D,hit,E) | learned model | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | R(E,stick,END) | learned model | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(A) | sweep 1 | -0.333333333333 | -0.333333333333 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(B) | sweep 1 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(C) | sweep 1 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(D) | sweep 1 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(E) | sweep 1 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(A) | sweep 2 | -0.333333333333 | -0.333333333333 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(B) | sweep 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(C) | sweep 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(D) | sweep 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| model-based | V(E) | sweep 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(A) | game 1 step 1 | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(B) | game 1 step 2 | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(A) | game 2 step 1 | -1 | -1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(C) | game 3 step 1 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(D) | game 3 step 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(E) | game 3 step 3 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(A) | game 4 step 1 | -1 | -1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | G(B) | game 4 step 2 | -1 | -1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | n(A) | after 4 games | 3 | 3 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | mean(A) | after 4 games | -0.333333333333 | -0.333333333333 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | n(B) | after 4 games | 2 | 2 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | mean(B) | after 4 games | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | n(C) | after 4 games | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | mean(C) | after 4 games | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | n(D) | after 4 games | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | mean(D) | after 4 games | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | n(E) | after 4 games | 1 | 1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Monte Carlo | mean(E) | after 4 games | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 1 update 1 (game 1 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(B) new | pass 1 update 2 (game 1 step 2) | 0.1 | 0.1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 1 update 3 (game 2 step 1) | -0.1 | -0.1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(C) new | pass 1 update 4 (game 3 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(D) new | pass 1 update 5 (game 3 step 2) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(E) new | pass 1 update 6 (game 3 step 3) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 1 update 7 (game 4 step 1) | -0.08 | -0.08 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(B) new | pass 1 update 8 (game 4 step 2) | -0.01 | -0.01 | -8.674e-18 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 2 update 9 (game 1 step 1) | -0.073 | -0.073 | -1.388e-17 | none: same value, difference is floating-point rounding |
| TD(0) | V(B) new | pass 2 update 10 (game 1 step 2) | 0.091 | 0.091 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 2 update 11 (game 2 step 1) | -0.1657 | -0.1657 | -2.776e-17 | none: same value, difference is floating-point rounding |
| TD(0) | V(C) new | pass 2 update 12 (game 3 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(D) new | pass 2 update 13 (game 3 step 2) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(E) new | pass 2 update 14 (game 3 step 3) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) new | pass 2 update 15 (game 4 step 1) | -0.14003 | -0.14003 | -2.776e-17 | none: same value, difference is floating-point rounding |
| TD(0) | V(B) new | pass 2 update 16 (game 4 step 2) | -0.0181 | -0.0181 | -3.469e-18 | none: same value, difference is floating-point rounding |
| TD(0) | V(A) | final after pass 2 | -0.14003 | -0.14003 | -2.776e-17 | none: same value, difference is floating-point rounding |
| TD(0) | V(B) | final after pass 2 | -0.0181 | -0.0181 | -3.469e-18 | none: same value, difference is floating-point rounding |
| TD(0) | V(C) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(D) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| TD(0) | V(E) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 1 update 1 (game 1 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,stick) new | pass 1 update 2 (game 1 step 2) | 0.1 | 0.1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 1 update 3 (game 2 step 1) | -0.1 | -0.1 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(C,hit) new | pass 1 update 4 (game 3 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(D,hit) new | pass 1 update 5 (game 3 step 2) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(E,stick) new | pass 1 update 6 (game 3 step 3) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 1 update 7 (game 4 step 1) | -0.08 | -0.08 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,stick) new | pass 1 update 8 (game 4 step 2) | -0.01 | -0.01 | -8.674e-18 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 2 update 9 (game 1 step 1) | -0.072 | -0.072 | -1.388e-17 | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,stick) new | pass 2 update 10 (game 1 step 2) | 0.091 | 0.091 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 2 update 11 (game 2 step 1) | -0.1648 | -0.1648 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(C,hit) new | pass 2 update 12 (game 3 step 1) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(D,hit) new | pass 2 update 13 (game 3 step 2) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(E,stick) new | pass 2 update 14 (game 3 step 3) | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) new | pass 2 update 15 (game 4 step 1) | -0.13922 | -0.13922 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,stick) new | pass 2 update 16 (game 4 step 2) | -0.0181 | -0.0181 | -3.469e-18 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,hit) | final after pass 2 | -0.13922 | -0.13922 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(A,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | greedy(A) | final after pass 2 | stick | stick | - | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(B,stick) | final after pass 2 | -0.0181 | -0.0181 | -3.469e-18 | none: same value, difference is floating-point rounding |
| Q-learning | greedy(B) | final after pass 2 | hit | hit | - | none: same value, difference is floating-point rounding |
| Q-learning | Q(C,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(C,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | greedy(C) | final after pass 2 | tie | tie | - | none: same value, difference is floating-point rounding |
| Q-learning | Q(D,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(D,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | greedy(D) | final after pass 2 | tie | tie | - | none: same value, difference is floating-point rounding |
| Q-learning | Q(E,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | Q(E,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | none: same value, difference is floating-point rounding |
| Q-learning | greedy(E) | final after pass 2 | tie | tie | - | none: same value, difference is floating-point rounding |

## Part D — Simulated games

### Fixed-policy value estimates

For seeds 11, 22 and 33 I played 10,000 games each with the policy "hit below 20, stick at 20 or 21". The environment was seeded at the first reset only. The games are saved in `outputs/fixed-policy/games_seed11.csv`, `..._seed22.csv` and `..._seed33.csv` (17,958, 18,036 and 17,912 transitions). The three learners read these saved files in the same order. Terminal transitions were changed to END for the learners; the log keeps the raw observation that Gymnasium returned. No game hit the 100-action safety limit.

The baseline policy loses most games: the average reward per game in these logs is −0.3424, −0.3507 and −0.3585 for seeds 11, 22 and 33 (2,991 / 6,415 / 594, 2,940 / 6,447 / 613 and 2,904 / 6,489 / 607 wins / losses / draws). It busts in 61.5%, 61.8% and 62.3% of the games.

Files: estimates of all methods at 100, 1,000 and 10,000 games with visit counts and status are in `outputs/fixed-policy/values_seed*.csv`. The tables by player sum and dealer card, for usable ace and no usable ace, with visit counts, are in `outputs/fixed-policy/value_tables_seed*.md` (after 10,000 games). A cell with `—` means no estimate. `state_comparison_seed*.csv` compares the methods at the most and least visited states.

**Model-based convergence** (tolerance 0.000001, at most 10,000 synchronous sweeps). It converged in every case, after 5 to 12 sweeps.

| Seed | Games | States with an estimate (of 280) | Sweeps | Converged | Final max change |
| --- | ---: | ---: | ---: | --- | ---: |
| 11 | 100 | 96 | 6 | True | 0.000e+00 |
| 11 | 1,000 | 243 | 12 | True | 2.198e-10 |
| 11 | 10,000 | 280 | 11 | True | 3.415e-07 |
| 22 | 100 | 116 | 6 | True | 0.000e+00 |
| 22 | 1,000 | 245 | 10 | True | 5.023e-07 |
| 22 | 10,000 | 280 | 11 | True | 9.138e-08 |
| 33 | 100 | 118 | 5 | True | 0.000e+00 |
| 33 | 1,000 | 247 | 11 | True | 1.287e-07 |
| 33 | 10,000 | 280 | 11 | True | 1.817e-07 |

**Missing estimates.** After 100 games only 96, 116 and 118 of the 280 possible states had been seen. After 1,000 games it was 243, 245 and 247. After 10,000 games all 280 states had been seen in every seed. A state that was never visited has no estimate in any method and its cell stays `—`. I did not fill it from the game rules, and I did not show the initial zero as an estimate. In the model-based sweeps no state was "without an estimate" among the states seen, and no value was affected by a missing successor. The reason is simple: every non-terminal state that is a successor was also visited as the starting state of the next decision, because the games are complete and the policy always has to choose hit or stick.

**How the methods differ.** I compared the Monte Carlo (MC) mean with the other two methods in every state of every seed (state-seed pairs) and grouped them by the number of visits of the state.

| Games | Visits of the state | State-seed pairs | Mean abs. difference TD(0) − MC | Mean abs. difference model-based − MC |
| ---: | --- | ---: | ---: | ---: |
| 100 | 1–9 | 330 | 0.777 | 0.107 |
| 1,000 | 1–9 | 536 | 0.564 | 0.328 |
| 1,000 | 10–49 | 193 | 0.184 | 0.065 |
| 1,000 | 50–199 | 6 | 0.072 | 0.021 |
| 10,000 | 1–9 | 110 | 0.372 | 0.292 |
| 10,000 | 10–49 | 383 | 0.172 | 0.130 |
| 10,000 | 50–199 | 316 | 0.097 | 0.026 |
| 10,000 | 200 and more | 31 | 0.101 | 0.016 |

Examples after 10,000 games (value (visits)); model-based / Monte Carlo / TD(0):

| State (sum, dealer, ace) | Seed 11 | Seed 22 | Seed 33 |
| --- | --- | --- | --- |
| (20, 10, no): frequent | +0.416 (606) / +0.416 / +0.439 | +0.417 (633) / +0.417 / +0.094 | +0.455 (616) / +0.455 / +0.493 |
| (12, 10, no): frequent | −0.564 (370) / −0.616 / −0.434 | −0.541 (385) / −0.571 / −0.695 | −0.605 (349) / −0.553 / −0.586 |
| (12, 4, yes): rare | −0.666 (1) / −1.000 / −0.074 | −0.616 (2) / −0.500 / −0.044 | −0.574 (4) / +0.000 / −0.104 |
| (19, 6, yes): rare | −0.586 (3) / −1.000 / −0.167 | −0.168 (19) / −0.421 / −0.029 | −0.461 (10) / −0.600 / −0.241 |

For the state (20, 10, no ace) in seed 22 the estimates change with the number of games like this (visits 4, 65, 633; model-based = MC): MC +0.500, +0.400, +0.417; TD(0) +0.173, +0.285, +0.094.

What I see:

- **More games help the frequent states.** For states with 50 or more visits the three methods are close (differences of 0.1 or less), and the MC estimates of the same state in different seeds are close too: the average range over the three seeds is 0.058 for states with 200 or more visits, 0.115 for 50–199, 0.338 for 10–49 and 0.690 for 1–9 visits. A rare state has very different estimates in different seeds because it is based on a few games.
- **TD(0) starts too close to 0.** The table starts at zero and each update moves only 10% of the way. This is why after 100 games the average difference between TD(0) and MC for states with 1–9 visits is 0.777, and even after 10,000 games the rare state (12, 4, yes) in seed 11 has TD −0.074 after one visit with return −1, while MC says −1.000. This is the initial-value bias.
- **TD(0) does not settle to the mean.** With a constant learning rate 0.1 the value follows roughly the last ten outcomes. This is why TD(0) of (20, 10, no ace) in seed 22 is +0.094 after 10,000 games while MC is +0.417 for the same 633 visits. It is a noisy estimate and depends on the last games.
- **Model-based is close to MC but not equal.** For states where the policy sticks (sums 20 and 21), the game ends at once, so the model-based value is exactly the MC mean (the table shows the same number). For other states the model pools the experience of the successor states, so a rare state borrows information from frequent states. So for a rare state it is less extreme than a single MC sample (for example (12, 4, yes), seed 11: model −0.666, MC −1.000 from one visit). Across the three seeds, the model-based estimates of the same state differ less than the MC estimates: after 10,000 games the average range over seeds is 0.243 (model-based) against 0.690 (MC) for states with 1–9 visits, and 0.170 against 0.338 for 10–49 visits. TD(0) has a range of 0.143 for rare states (it stays near 0) but 0.222–0.223 for states with 50 or more visits, which is the noise of the constant learning rate. I have no exact reference value, so I cannot say which estimate is closer to the truth. The price of the model-based method is that the Markov assumption is built in.

### Q-learning and baseline evaluation

Training: fresh tables, 50,000 games per seed, learning rate 0.1, discount 1.0. Exploration with ε = 0.2 chose uniformly between stick and hit; greedy ties were broken at random with a seeded generator (also for ε = 0). The frozen tables and the baseline were evaluated for 10,000 new games, greedy, without updates and without exploration, with the environment restarted with the same evaluation seed for each policy. No training game and no evaluation game hit the 100-action limit (cut-offs: 0 in all 15 runs), so no game was excluded.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward | Difference vs baseline |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | baseline | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |  |
| 11 | Q-learning epsilon 0.2 | 1011 | 4182 | 4897 | 921 | 0 | -0.0715 | +0.2785 |
| 11 | Q-learning epsilon 0 | 1011 | 4140 | 4837 | 1023 | 0 | -0.0697 | +0.2803 |
| 22 | baseline | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |  |
| 22 | Q-learning epsilon 0.2 | 1022 | 4265 | 4841 | 894 | 0 | -0.0576 | +0.2970 |
| 22 | Q-learning epsilon 0 | 1022 | 4100 | 4979 | 921 | 0 | -0.0879 | +0.2667 |
| 33 | baseline | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |  |
| 33 | Q-learning epsilon 0.2 | 1033 | 4230 | 4947 | 823 | 0 | -0.0717 | +0.2829 |
| 33 | Q-learning epsilon 0 | 1033 | 4242 | 4834 | 924 | 0 | -0.0592 | +0.2954 |

The same table is in `outputs/q-learning/evaluation_summary.md` and `.csv`. In evaluation no greedy decision was an exact tie (column `tie_decisions` in the CSV is 0).

### Plots and learned policies

- Training curves (blocks of 1,000 games, solid lines) with the evaluation results of the frozen tables and of the baseline (dashed and dotted lines): `outputs/plots/training_mean_reward_blocks.png`. Bar chart of the nine evaluations: `outputs/plots/evaluation_mean_reward.png`.
- Q-values, state-action visit counts and greedy choice for every state, with the usable-ace flag in a column: `outputs/q-learning/q_table_seed{11,22,33}_eps{0.2,0}.csv`.
- Hit/stick tables by sum and dealer card, separately for usable ace and no usable ace: `outputs/q-learning/policy_seed{11,22,33}_eps{0.2,0}.md` (`H`/`S` both actions tried; lowercase `h`/`s` greedy choice rests on an untried action; `=` tie; `.` never visited).
- Mean training reward per block: `outputs/q-learning/training_blocks_*.csv`.

Training curves (mean reward of the first 5 blocks and of the last 10 blocks, my numbers from the block files):

| Seed | ε = 0.2: first 5 → last 10 | ε = 0: first 5 → last 10 |
| --- | --- | --- |
| 11 | −0.1806 → −0.1071 | −0.1140 → −0.0539 |
| 22 | −0.2044 → −0.1253 | −0.1404 → −0.0791 |
| 33 | −0.1884 → −0.1253 | −0.1132 → −0.0551 |

### Explain your results

**Prediction versus control.** Model-based learning, Monte Carlo and TD(0) *evaluate* the fixed policy "hit below 20": they say how good each state is when I follow it, but they never change the policy. Model-based learns a model (counts, probabilities, mean rewards) and computes state values from it; MC and TD(0) learn state values directly from experience. Q-learning learns *action* values Q(s, a) and chooses actions from them, so it is control: it can find a better policy than the one that gave the data.

**Terminal transitions.** When the game ends, the next state is END with value 0, so the target is only the reward (TD: r; Q-learning: r). Without this, the learner would add the value of an observation that Gymnasium returns after a bust (a sum over 21) and the targets would be wrong. For non-terminal hits the reward is 0 and the target is the value of the next state, so the final result travels back one step at a time (TD, Q) or all at once (MC).

**Usable aces.** The flag changes the decision. Under the baseline, the average result of a hand with a usable ace is clearly better than that of a hard hand with the same sum (my data, Monte Carlo, 10,000 games, all three seeds pooled and weighted by visits):

| Sum | No usable ace | Usable ace |
| ---: | ---: | ---: |
| 12 | −0.563 | −0.250 |
| 14 | −0.606 | −0.274 |
| 16 | −0.680 | −0.352 |
| 17 | −0.685 | −0.369 |
| 19 | −0.726 | −0.440 |

The learned policies also differ. For hard hands, in the cells with at least 50 visits in a run, all six Q-learning runs stick at 18, 19, 20 and 21 (60 of 60 cells for each of 18–21) and mostly stick at 17 (48 of 60); at 12 and 13 they mostly hit (50 of 60 and 45 of 60). The baseline hits at 17, 18 and 19, so this is the main change. With a usable ace the policies hit at soft 12–17 almost always (for soft 17: 53 of 58 cells) and stick at soft 20 and 21 (55 of 60, 59 of 60); soft 18 and 19 are mixed (hit in 43 of 60 and in 22 of 60 cells).

**Exploration.** With ε = 0.2 all 280 states had both actions tried in all three seeds. With ε = 0 only the greedy choice is played (and random tie-breaking), so 19, 18 and 16 states in seeds 11, 22 and 33 have only one action tried; 261, 262 and 264 states have both. For those states the greedy choice can rest on an untried action with Q = 0 (lowercase letters in the policy tables). The training curve of ε = 0.2 is lower than the one of ε = 0 (last-10-blocks mean −0.107, −0.125 and −0.125 against −0.054, −0.079 and −0.055) because 20% of its moves are random on purpose. The frozen tables are evaluated without exploration, so the evaluation of ε = 0.2 (−0.0715, −0.0576, −0.0717) is better than its training curve. In evaluation neither value of ε is consistently better: ε = 0 is better in seeds 11 (by 0.0018) and 33 (by 0.0125), ε = 0.2 is better in seed 22 (by 0.0303). The standard error of one evaluation mean is about 0.009–0.010 (computed from the wins and losses), so these differences are between 0.1 and 2.3 standard errors of the difference. I cannot say that one value is better. For this small problem, where every action is tried often anyway because the games are random, exploration did not make a clear difference.

**Coverage and limited visits.** In all six Q-learning runs all 280 states were visited, with at least 12 visits in total (the median is between 157 and 177 visits per state and the maximum between 2,294 and 2,560). Even so, some cells are noisy: with a constant learning rate 0.1 the Q-values move with the last few outcomes. Across the six runs, I compared the greedy choice in the 117 cells that have at least 200 visits in every run. All six runs agree in 78 cells and disagree in 39. The disagreements are almost all in hard sums 12–17 (37 of 39; the other two are one cell at soft 19 and one at soft 20), where the two actions are closer in value: the average difference between Q(hit) and Q(stick) in these 39 cells is 0.327, against 0.648 in the 78 cells where all runs agree. For sums 18–21 without an ace the runs agree, and they stick.

**Variation across seeds.** Evaluation mean rewards of the Q-learning tables go from −0.0879 to −0.0576; the baseline is between −0.3500 and −0.3546. The three seeds are therefore consistent about the main result, but the individual tables are different and so are their hit/stick cells.

**Did Q-learning improve on the baseline?** Yes in all six runs, with no failure: every frozen table has a higher mean reward than the baseline for the same evaluation seed (by +0.2667 to +0.2970), a win rate of 41.0–42.6% against 29.3–29.6%, and fewer losses (48.3–49.8% against 64.6–65.0%). The improvement is more than 20 standard errors of the difference, so it is not a matter of chance. Still, the tables are not perfect: the mean reward is still negative (−0.058 to −0.088), so the player still loses on average, and the baseline "hit below 20" is a weak baseline (it hits at 17–19 and busts in about 62% of games). The result also does not prove that finite training always improves a policy; it is what happened in these six runs. I have no exact reference value to say how far the tables are from the best policy.
