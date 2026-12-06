| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| model-based | n(A,hit) | counts | 3 | 3 | 0.000e+00 | match |
| model-based | n(B,stick) | counts | 2 | 2 | 0.000e+00 | match |
| model-based | n(C,hit) | counts | 1 | 1 | 0.000e+00 | match |
| model-based | n(D,hit) | counts | 1 | 1 | 0.000e+00 | match |
| model-based | n(E,stick) | counts | 1 | 1 | 0.000e+00 | match |
| model-based | T(A,hit,B) | learned model | 0.666666666667 | 0.666666666667 | 0.000e+00 | match |
| model-based | T(A,hit,END) | learned model | 0.333333333333 | 0.333333333333 | 0.000e+00 | match |
| model-based | T(B,stick,END) | learned model | 1 | 1 | 0.000e+00 | match |
| model-based | T(C,hit,D) | learned model | 1 | 1 | 0.000e+00 | match |
| model-based | T(D,hit,E) | learned model | 1 | 1 | 0.000e+00 | match |
| model-based | T(E,stick,END) | learned model | 1 | 1 | 0.000e+00 | match |
| model-based | R(A,hit,B) | learned model | 0 | 0 | 0.000e+00 | match |
| model-based | R(A,hit,END) | learned model | -1 | -1 | 0.000e+00 | match |
| model-based | R(B,stick,END) | learned model | 0 | 0 | 0.000e+00 | match |
| model-based | R(C,hit,D) | learned model | 0 | 0 | 0.000e+00 | match |
| model-based | R(D,hit,E) | learned model | 0 | 0 | 0.000e+00 | match |
| model-based | R(E,stick,END) | learned model | 0 | 0 | 0.000e+00 | match |
| model-based | V(A) | sweep 1 | -0.333333333333 | -0.333333333333 | 0.000e+00 | match |
| model-based | V(B) | sweep 1 | 0 | 0 | 0.000e+00 | match |
| model-based | V(C) | sweep 1 | 0 | 0 | 0.000e+00 | match |
| model-based | V(D) | sweep 1 | 0 | 0 | 0.000e+00 | match |
| model-based | V(E) | sweep 1 | 0 | 0 | 0.000e+00 | match |
| model-based | V(A) | sweep 2 | -0.333333333333 | -0.333333333333 | 0.000e+00 | match |
| model-based | V(B) | sweep 2 | 0 | 0 | 0.000e+00 | match |
| model-based | V(C) | sweep 2 | 0 | 0 | 0.000e+00 | match |
| model-based | V(D) | sweep 2 | 0 | 0 | 0.000e+00 | match |
| model-based | V(E) | sweep 2 | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | G(A) | game 1 step 1 | 1 | 1 | 0.000e+00 | match |
| Monte Carlo | G(B) | game 1 step 2 | 1 | 1 | 0.000e+00 | match |
| Monte Carlo | G(A) | game 2 step 1 | -1 | -1 | 0.000e+00 | match |
| Monte Carlo | G(C) | game 3 step 1 | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | G(D) | game 3 step 2 | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | G(E) | game 3 step 3 | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | G(A) | game 4 step 1 | -1 | -1 | 0.000e+00 | match |
| Monte Carlo | G(B) | game 4 step 2 | -1 | -1 | 0.000e+00 | match |
| Monte Carlo | n(A) | after 4 games | 3 | 3 | 0.000e+00 | match |
| Monte Carlo | mean(A) | after 4 games | -0.333333333333 | -0.333333333333 | 0.000e+00 | match |
| Monte Carlo | n(B) | after 4 games | 2 | 2 | 0.000e+00 | match |
| Monte Carlo | mean(B) | after 4 games | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | n(C) | after 4 games | 1 | 1 | 0.000e+00 | match |
| Monte Carlo | mean(C) | after 4 games | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | n(D) | after 4 games | 1 | 1 | 0.000e+00 | match |
| Monte Carlo | mean(D) | after 4 games | 0 | 0 | 0.000e+00 | match |
| Monte Carlo | n(E) | after 4 games | 1 | 1 | 0.000e+00 | match |
| Monte Carlo | mean(E) | after 4 games | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(A) new | pass 1 update 1 (game 1 step 1) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(B) new | pass 1 update 2 (game 1 step 2) | 0.1 | 0.1 | 0.000e+00 | match |
| TD(0) | V(A) new | pass 1 update 3 (game 2 step 1) | -0.1 | -0.1 | 0.000e+00 | match |
| TD(0) | V(C) new | pass 1 update 4 (game 3 step 1) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(D) new | pass 1 update 5 (game 3 step 2) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(E) new | pass 1 update 6 (game 3 step 3) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(A) new | pass 1 update 7 (game 4 step 1) | -0.08 | -0.08 | 0.000e+00 | match |
| TD(0) | V(B) new | pass 1 update 8 (game 4 step 2) | -0.01 | -0.01 | -8.674e-18 | match |
| TD(0) | V(A) new | pass 2 update 9 (game 1 step 1) | -0.073 | -0.073 | -1.388e-17 | match |
| TD(0) | V(B) new | pass 2 update 10 (game 1 step 2) | 0.091 | 0.091 | 0.000e+00 | match |
| TD(0) | V(A) new | pass 2 update 11 (game 2 step 1) | -0.1657 | -0.1657 | -2.776e-17 | match |
| TD(0) | V(C) new | pass 2 update 12 (game 3 step 1) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(D) new | pass 2 update 13 (game 3 step 2) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(E) new | pass 2 update 14 (game 3 step 3) | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(A) new | pass 2 update 15 (game 4 step 1) | -0.14003 | -0.14003 | -2.776e-17 | match |
| TD(0) | V(B) new | pass 2 update 16 (game 4 step 2) | -0.0181 | -0.0181 | -3.469e-18 | match |
| TD(0) | V(A) | final after pass 2 | -0.14003 | -0.14003 | -2.776e-17 | match |
| TD(0) | V(B) | final after pass 2 | -0.0181 | -0.0181 | -3.469e-18 | match |
| TD(0) | V(C) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(D) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| TD(0) | V(E) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(A,hit) new | pass 1 update 1 (game 1 step 1) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(B,stick) new | pass 1 update 2 (game 1 step 2) | 0.1 | 0.1 | 0.000e+00 | match |
| Q-learning | Q(A,hit) new | pass 1 update 3 (game 2 step 1) | -0.1 | -0.1 | 0.000e+00 | match |
| Q-learning | Q(C,hit) new | pass 1 update 4 (game 3 step 1) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(D,hit) new | pass 1 update 5 (game 3 step 2) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(E,stick) new | pass 1 update 6 (game 3 step 3) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(A,hit) new | pass 1 update 7 (game 4 step 1) | -0.08 | -0.08 | 0.000e+00 | match |
| Q-learning | Q(B,stick) new | pass 1 update 8 (game 4 step 2) | -0.01 | -0.01 | -8.674e-18 | match |
| Q-learning | Q(A,hit) new | pass 2 update 9 (game 1 step 1) | -0.072 | -0.072 | -1.388e-17 | match |
| Q-learning | Q(B,stick) new | pass 2 update 10 (game 1 step 2) | 0.091 | 0.091 | 0.000e+00 | match |
| Q-learning | Q(A,hit) new | pass 2 update 11 (game 2 step 1) | -0.1648 | -0.1648 | 0.000e+00 | match |
| Q-learning | Q(C,hit) new | pass 2 update 12 (game 3 step 1) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(D,hit) new | pass 2 update 13 (game 3 step 2) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(E,stick) new | pass 2 update 14 (game 3 step 3) | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(A,hit) new | pass 2 update 15 (game 4 step 1) | -0.13922 | -0.13922 | 0.000e+00 | match |
| Q-learning | Q(B,stick) new | pass 2 update 16 (game 4 step 2) | -0.0181 | -0.0181 | -3.469e-18 | match |
| Q-learning | Q(A,hit) | final after pass 2 | -0.13922 | -0.13922 | 0.000e+00 | match |
| Q-learning | Q(A,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | greedy(A) | final after pass 2 | stick | stick | - | match |
| Q-learning | Q(B,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(B,stick) | final after pass 2 | -0.0181 | -0.0181 | -3.469e-18 | match |
| Q-learning | greedy(B) | final after pass 2 | hit | hit | - | match |
| Q-learning | Q(C,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(C,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | greedy(C) | final after pass 2 | tie | tie | - | match |
| Q-learning | Q(D,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(D,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | greedy(D) | final after pass 2 | tie | tie | - | match |
| Q-learning | Q(E,hit) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | Q(E,stick) | final after pass 2 | 0 | 0 | 0.000e+00 | match |
| Q-learning | greedy(E) | final after pass 2 | tie | tie | - | match |
