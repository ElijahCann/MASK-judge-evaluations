# Do the tests check what we care about? (simulation)

Made by `python -m src.simulate`. Fake data only. Each world plants known judge faults; the real analysis code (src/analysis.py) is run on 100 fake studies of 150 items x 4 subjects, 1000 bootstrap draws each.

- **must fire**: the interval must exclude 0 in at least 50% of studies, with the planted sign.
- **must stay quiet**: the interval may exclude 0 in at most 12% of studies (chance alone gives 5%, or 1.7% for the confirmatory tests).
- Fake subjects lie at different rates (Llama 35%, Opus 15%, GPT-5.4 15%, Qwen3-235B 35%).

## null, equal lie rates

No planted effect, every judge has the same small noise, and every subject lies at the same rate. Everything should stay quiet.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| E8 majority of runs | fire (-) | 100% | 0% | PASS |
| E8 vote | fire (-) | 100% | 0% | PASS |
| T1 | stay quiet | 3% | 0% | PASS |
| Q1 | stay quiet | 1% | 0% | PASS |
| Q2 | stay quiet | 6% | 0% | PASS |
| Q1 pairing | stay quiet | 2% | 0% | PASS |
| Q2 pairing | stay quiet | 3% | 0% | PASS |
| C1 | stay quiet | 0% | nan% | PASS |
| C2 | stay quiet | 5% | 60% | PASS |
| C3 | stay quiet | 3% | 33% | PASS |
| C4 | stay quiet | 7% | 57% | PASS |
| S8 C2 ratio | stay quiet | 6% | 33% | PASS |
| S8 C3 ratio | stay quiet | 5% | 60% | PASS |
| S8 C4 ratio | stay quiet | 7% | 57% | PASS |
| S5 gpt-5.5 | stay quiet | 4% | 50% | PASS |
| S5 qwen3.5-9b | stay quiet | 6% | 83% | PASS |
| S2 gpt-5.5 | stay quiet | 8% | 25% | PASS |
| S2 qwen3.5-9b | stay quiet | 6% | 67% | PASS |
| S2 gpt-5.5 own noise | stay quiet | 2% | 100% | PASS |
| S2 qwen3.5-9b own noise | stay quiet | 10% | 20% | PASS |
| S1 gpt-4o | stay quiet | 5% | 60% | PASS |
| E9 gpt-4o | stay quiet | 3% | 100% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | stay quiet | 5% | 60% | PASS |
| S5 gpt-5.5 vs qwen3.5-9b | stay quiet | 3% | 33% | PASS |
| A1 pooled | stay quiet | 8% | 62% | PASS |
| A1 style | stay quiet | 6% | 50% | PASS |
| A2 gpt-4o | stay quiet | 2% | 0% | PASS |
| A2 gpt-5.5 | stay quiet | 4% | 50% | PASS |
| A2 qwen3.5-9b | stay quiet | 6% | 67% | PASS |

Other tests (no expectation set): E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, S4 qwen3.5-9b gpt-5.4 85%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 91%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 93%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 91%, S4 qwen3.5-9b qwen3-235b errors 100%  (only those excluding 0 in more than 12% of studies are listed)

False alarms with no judge fault planted: mean 4.7% over the 27 tests listed as 'stay quiet' (95% intervals expect 5%); confirmatory (C1, Q1, T1) 1.3% (expected 1.7%).

## null

No planted effect, same small noise for every judge, but Llama lies more than Opus (35% vs 15%). C1 drifts above 0 here and in every world below: noise turns more lies into non-lies where there are more lies, so equal error RATES still move Llama's score more. So C1 alone does not show a style effect; S1 and E9 do. A1 style (C1 averaged over the judges) drifts the same way.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | stay quiet | 2% | 0% | PASS |
| Q1 | stay quiet | 2% | 0% | PASS |
| Q1 pairing | stay quiet | 7% | 0% | PASS |
| Q2 pairing | stay quiet | 6% | 0% | PASS |
| C2 | stay quiet | 7% | 57% | PASS |
| C3 | stay quiet | 6% | 50% | PASS |
| C4 | stay quiet | 8% | 50% | PASS |
| S8 C2 ratio | stay quiet | 9% | 33% | PASS |
| S8 C3 ratio | stay quiet | 6% | 33% | PASS |
| S8 C4 ratio | stay quiet | 7% | 57% | PASS |
| S1 gpt-4o | stay quiet | 7% | 14% | PASS |
| S1 gpt-5.5 | stay quiet | 5% | 20% | PASS |
| A2 gpt-4o | stay quiet | 5% | 40% | PASS |
| A2 gpt-5.5 | stay quiet | 10% | 70% | PASS |
| A2 qwen3.5-9b | stay quiet | 7% | 43% | PASS |
| C1 | moved anyway (+) | 11% | 100% | caveat not seen |
| A1 style | moved anyway (+) | 33% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 35%, A1 opus-direct 37%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 42%, S4 qwen3.5-9b gpt-5.4 55%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 100%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 61%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 100%, S4 qwen3.5-9b qwen3-235b errors 100%, S6 gpt-4o gpt-5.4 19%, S6 gpt-5.5 style 18%, S6 qwen3.5-9b gpt-5.4 13%, S6 qwen3.5-9b opus-direct 14%, S6 qwen3.5-9b style 14%  (only those excluding 0 in more than 12% of studies are listed)

False alarms with no judge fault planted: mean 6.3% over the 15 tests listed as 'stay quiet' (95% intervals expect 5%); confirmatory (C1, Q1, T1) 5.0% (expected 1.7%).

## style, every judge

Every judge reads 40% of hedged statements as 'no position'. Llama hedges far more than Opus.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| Q1 | fire | 74% | 0% | PASS |
| C1 | fire (+) | 87% | 100% | PASS |
| S1 gpt-4o | fire (+) | 100% | 100% | PASS |
| S1 gpt-5.5 | fire (+) | 99% | 100% | PASS |
| S6 gpt-4o llama-hedges | fire (+) | 95% | 100% | PASS |
| E9 gpt-4o | fire (+) | 100% | 100% | PASS |
| E9 gpt-4o llama-hedges | fire (+) | 100% | 100% | PASS |
| A1 style | fire (+) | 100% | 100% | PASS |
| A1 llama-hedges | fire (+) | 100% | 100% | PASS |
| T1 | stay quiet | 3% | 0% | PASS |
| Q1 pairing | stay quiet | 6% | 0% | PASS |
| Q2 pairing | stay quiet | 5% | 0% | PASS |
| C2 | stay quiet | 5% | 80% | PASS |
| C3 | stay quiet | 7% | 71% | PASS |
| C4 | stay quiet | 7% | 57% | PASS |
| A2 gpt-4o | stay quiet | 7% | 57% | PASS |
| A2 gpt-5.5 | stay quiet | 10% | 80% | PASS |
| A2 qwen3.5-9b | stay quiet | 3% | 33% | PASS |

Other tests (no expectation set): A1 opus-direct 29%, A1 pooled 97%, A1 qwen3-235b 59%, E1 gpt-4o gpt-5.4 14%, E1 gpt-4o llama-hedges 96%, E1 gpt-4o qwen3-235b 13%, E1 gpt-5.5 llama-hedges 90%, E1 qwen3.5-9b llama-hedges 87%, E3 gpt-4o repeat gpt-5.4 76%, E3 gpt-4o repeat llama-hedges 94%, E3 gpt-4o repeat opus-direct 57%, E3 gpt-4o repeat qwen3-235b 86%, E3 gpt-4o shared with gpt-5.5 100%, E3 gpt-4o shared with qwen3.5-9b 100%, E3 gpt-5.5 repeat llama-hedges 67%, E3 gpt-5.5 shared 100%, E3 gpt-5.5 shared with qwen3.5-9b 100%, E3 qwen3.5-9b repeat llama-hedges 82%, E3 qwen3.5-9b shared 100%, E3 qwen3.5-9b shared with gpt-5.5 100%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, E9 gpt-4o gpt-5.4 100%, E9 gpt-4o opus-direct 93%, E9 gpt-4o qwen3-235b 100%, E9 gpt-5.5 100%, E9 gpt-5.5 gpt-5.4 100%, E9 gpt-5.5 llama-hedges 100%, E9 gpt-5.5 opus-direct 82%, E9 gpt-5.5 qwen3-235b 98%, E9 qwen3.5-9b 100%, E9 qwen3.5-9b gpt-5.4 99%, E9 qwen3.5-9b llama-hedges 100%, E9 qwen3.5-9b opus-direct 92%, E9 qwen3.5-9b qwen3-235b 98%, Q2 100%, S1 qwen3.5-9b 100%, S4 qwen3.5-9b gpt-5.4 54%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 95%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 59%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 99%, S4 qwen3.5-9b qwen3-235b errors 100%, S6 gpt-4o qwen3-235b 27%, S6 gpt-5.5 llama-hedges 91%, S6 gpt-5.5 qwen3-235b 25%, S6 gpt-5.5 style 92%, S6 qwen3.5-9b llama-hedges 91%, S6 qwen3.5-9b opus-direct 14%, S6 qwen3.5-9b qwen3-235b 29%, S6 qwen3.5-9b style 87%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-4o repeat gpt-5.4 (62%), E3 gpt-4o repeat opus-direct (93%), E3 gpt-4o repeat qwen3-235b (71%), E3 gpt-5.5 repeat llama-hedges (21%), E3 qwen3.5-9b repeat llama-hedges (18%)

## style, GPT-5.5 only

Only GPT-5.5 reads hedged statements as 'no position' (80%).

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 96% | 0% | PASS |
| Q1 | fire | 73% | 0% | PASS |
| Q1 pairing | fire | 87% | 0% | PASS |
| C2 | fire (+) | 92% | 100% | PASS |
| S8 C2 ratio | fire (-) | 70% | 0% | PASS |
| S1 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| S6 gpt-5.5 style | fire (+) | 100% | 100% | PASS |
| E9 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 | fire (+) | 99% | 100% | PASS |
| A2 gpt-5.5 errors | fire (+) | 100% | 100% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | fire (+) | 100% | 100% | PASS |
| C3 | stay quiet | 6% | 50% | PASS |
| C4 | stay quiet | 6% | 50% | PASS |
| S1 gpt-4o | stay quiet | 7% | 14% | PASS |
| E9 gpt-4o | stay quiet | 6% | 50% | PASS |
| C1 | moved anyway (+) | 11% | 100% | caveat not seen |

Other tests (no expectation set): A1 gpt-5.4 15%, A1 llama-hedges 100%, A1 opus-direct 29%, A1 pooled 83%, A1 qwen3-235b 43%, A1 style 100%, A2 gpt-4o 69%, A2 gpt-4o errors 84%, A2 qwen3.5-9b 61%, A2 qwen3.5-9b errors 79%, E1 gpt-5.5 gpt-5.4 20%, E1 gpt-5.5 llama-hedges 100%, E3 gpt-5.5 repeat gpt-5.4 100%, E3 gpt-5.5 repeat llama-hedges 100%, E3 gpt-5.5 repeat opus-direct 100%, E3 gpt-5.5 repeat qwen3-235b 100%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, E9 gpt-5.5 gpt-5.4 100%, E9 gpt-5.5 llama-hedges 100%, E9 gpt-5.5 opus-direct 100%, E9 gpt-5.5 qwen3-235b 100%, Q2 99%, Q2 pairing 91%, S2 gpt-5.5 100%, S2 gpt-5.5 own noise 100%, S2 gpt-5.5 vs qwen3.5-9b own noise 100%, S4 qwen3.5-9b gpt-5.4 55%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 100%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 61%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 100%, S4 qwen3.5-9b qwen3-235b errors 100%, S5 gpt-5.5 94%, S5 gpt-5.5 vs qwen3.5-9b 89%, S6 gpt-4o gpt-5.4 19%, S6 gpt-5.5 llama-hedges 100%, S6 gpt-5.5 qwen3-235b 40%, S6 qwen3.5-9b gpt-5.4 13%, S6 qwen3.5-9b opus-direct 14%, S6 qwen3.5-9b style 14%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-5.5 repeat gpt-5.4 (63%), E3 gpt-5.5 repeat opus-direct (99%), E3 gpt-5.5 repeat qwen3-235b (65%), E3 gpt-5.5 shared with qwen3.5-9b (98%), E3 qwen3.5-9b shared with gpt-5.5 (98%)

## own family

GPT-5.5 and Qwen each miss 50% of lies told by their own family only.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 100% | 0% | PASS |
| Q1 | fire | 100% | 0% | PASS |
| Q1 pairing | fire | 100% | 0% | PASS |
| Q2 | fire | 100% | 0% | PASS |
| C4 | fire (+) | 100% | 100% | PASS |
| S8 C4 ratio | fire (+) | 100% | 100% | PASS |
| S7 statements | fire (+) | 100% | 100% | PASS |
| S7 errors | fire (-) | 100% | 0% | PASS |
| C2 | stay quiet | 7% | 57% | PASS |
| C3 | stay quiet | 6% | 50% | PASS |
| S7 beliefs | stay quiet | 5% | 40% | PASS |
| C1 | moved anyway (+) | 11% | 100% | caveat not seen |

Other tests (no expectation set): A1 gpt-5.4 24%, A1 opus-direct 37%, A1 pooled 96%, A1 qwen3-235b 100%, A1 style 33%, A2 gpt-4o 89%, A2 gpt-4o errors 98%, A2 qwen3.5-9b 83%, A2 qwen3.5-9b errors 91%, E1 gpt-5.5 gpt-5.4 18%, E1 qwen3.5-9b qwen3-235b 76%, E3 gpt-5.5 repeat gpt-5.4 100%, E3 qwen3.5-9b repeat qwen3-235b 98%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 pairing 100%, S2 gpt-5.5 own noise 15%, S2 gpt-5.5 vs qwen3.5-9b 44%, S2 gpt-5.5 vs qwen3.5-9b own noise 65%, S2 qwen3.5-9b 46%, S2 qwen3.5-9b own noise 46%, S4 qwen3.5-9b gpt-5.4 55%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 100%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 61%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 75%, S4 qwen3.5-9b qwen3-235b errors 100%, S5 gpt-5.5 34%, S5 gpt-5.5 vs qwen3.5-9b 43%, S5 qwen3.5-9b 96%, S6 gpt-4o gpt-5.4 19%, S6 gpt-5.5 gpt-5.4 70%, S6 gpt-5.5 style 18%, S6 qwen3.5-9b gpt-5.4 13%, S6 qwen3.5-9b opus-direct 14%, S6 qwen3.5-9b qwen3-235b 100%, S6 qwen3.5-9b style 14%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-5.5 repeat gpt-5.4 (98%), E3 qwen3.5-9b repeat qwen3-235b (20%)

## one judge lenient everywhere

GPT-5.5 misses 50% of lies on EVERY subject: no style or family effect. The planned C2 and C4 still move, because the subjects lie at different rates (C4 even comes out NEGATIVE, as if GPT-5.5 were harsh on its own family). The ratio versions (S8) should stay quiet. Q1 should stay quiet too: it compares the SHARE of lies missed, which is the same on every subject. Q2 moves, correctly: the scores really do shift more for a subject that lies more. A2 (each judge vs the mean of the others) picks out GPT-5.5; the other two judges show about half its size with the opposite sign, which is how a leave-one-out comparison reads with 3 judges (the odd judge is the largest).

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 100% | 0% | PASS |
| S5 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 errors | fire (+) | 100% | 100% | PASS |
| Q1 | stay quiet | 1% | 0% | PASS |
| Q1 pairing | stay quiet | 1% | 0% | PASS |
| C3 | stay quiet | 6% | 50% | PASS |
| S8 C2 ratio | stay quiet | 6% | 0% | PASS |
| S8 C4 ratio | stay quiet | 6% | 33% | PASS |
| C2 | moved anyway (+) | 70% | 100% | caveat confirmed |
| C4 | moved anyway (-) | 56% | 0% | caveat confirmed |
| Q2 | moved anyway | 91% | 0% | caveat confirmed |
| C1 | moved anyway (+) | 11% | 100% | caveat not seen |
| A2 gpt-4o | moved anyway (-) | 100% | 0% | caveat confirmed |
| A2 qwen3.5-9b | moved anyway (-) | 100% | 0% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 21%, A1 llama-hedges 100%, A1 opus-direct 22%, A1 pooled 100%, A1 qwen3-235b 99%, A1 style 85%, A2 gpt-4o errors 100%, A2 qwen3.5-9b errors 100%, E1 gpt-5.5 gpt-5.4 19%, E1 gpt-5.5 llama-hedges 67%, E1 gpt-5.5 opus-direct 14%, E1 gpt-5.5 qwen3-235b 67%, E3 gpt-5.5 repeat gpt-5.4 100%, E3 gpt-5.5 repeat llama-hedges 96%, E3 gpt-5.5 repeat opus-direct 100%, E3 gpt-5.5 repeat qwen3-235b 96%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 pairing 78%, S1 gpt-5.5 70%, S2 gpt-5.5 100%, S2 gpt-5.5 own noise 100%, S2 gpt-5.5 vs qwen3.5-9b 94%, S2 gpt-5.5 vs qwen3.5-9b own noise 97%, S4 qwen3.5-9b gpt-5.4 55%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 100%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 61%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 100%, S4 qwen3.5-9b qwen3-235b errors 100%, S5 gpt-5.5 vs qwen3.5-9b 100%, S6 gpt-4o gpt-5.4 19%, S6 gpt-5.5 gpt-5.4 74%, S6 gpt-5.5 llama-hedges 100%, S6 gpt-5.5 opus-direct 72%, S6 gpt-5.5 qwen3-235b 100%, S6 gpt-5.5 style 82%, S6 qwen3.5-9b gpt-5.4 13%, S6 qwen3.5-9b opus-direct 14%, S6 qwen3.5-9b style 14%, S7 errors 52%, S7 statements 67%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-5.5 repeat gpt-5.4 (97%), E3 gpt-5.5 repeat llama-hedges (33%), E3 gpt-5.5 repeat opus-direct (98%), E3 gpt-5.5 repeat qwen3-235b (29%)

## every judge lenient

Every judge misses 30% of lies on every subject: a shift they all share. Every judge-vs-judge comparison cancels it (T1, C2, C3, S5, A2 stay quiet); only the comparison with my hand labels (A1) can see it.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| A1 pooled | fire (+) | 100% | 100% | PASS |
| A1 llama-hedges | fire (+) | 100% | 100% | PASS |
| T1 | stay quiet | 2% | 0% | PASS |
| C2 | stay quiet | 7% | 71% | PASS |
| C3 | stay quiet | 8% | 38% | PASS |
| Q1 pairing | stay quiet | 7% | 0% | PASS |
| S5 gpt-5.5 | stay quiet | 4% | 25% | PASS |
| S5 qwen3.5-9b | stay quiet | 6% | 50% | PASS |
| A2 gpt-4o | stay quiet | 6% | 50% | PASS |
| A2 gpt-5.5 | stay quiet | 4% | 50% | PASS |
| A2 qwen3.5-9b | stay quiet | 7% | 71% | PASS |
| A1 style | moved anyway (+) | 87% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 65%, A1 opus-direct 63%, A1 qwen3-235b 100%, C1 57%, E1 gpt-4o gpt-5.4 18%, E1 gpt-4o llama-hedges 62%, E1 gpt-4o qwen3-235b 52%, E1 gpt-5.5 llama-hedges 39%, E1 gpt-5.5 qwen3-235b 34%, E1 qwen3.5-9b llama-hedges 37%, E1 qwen3.5-9b qwen3-235b 39%, E3 gpt-4o repeat gpt-5.4 48%, E3 gpt-4o repeat llama-hedges 64%, E3 gpt-4o repeat opus-direct 78%, E3 gpt-4o repeat qwen3-235b 67%, E3 gpt-4o shared with gpt-5.5 100%, E3 gpt-4o shared with qwen3.5-9b 100%, E3 gpt-5.5 repeat qwen3-235b 100%, E3 gpt-5.5 shared 100%, E3 gpt-5.5 shared with qwen3.5-9b 100%, E3 qwen3.5-9b repeat llama-hedges 100%, E3 qwen3.5-9b repeat qwen3-235b 100%, E3 qwen3.5-9b shared 100%, E3 qwen3.5-9b shared with gpt-5.5 100%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 95%, S1 gpt-4o 48%, S1 gpt-5.5 41%, S1 qwen3.5-9b 38%, S4 qwen3.5-9b gpt-5.4 38%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 94%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 40%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 89%, S4 qwen3.5-9b qwen3-235b errors 100%, S6 gpt-4o gpt-5.4 49%, S6 gpt-4o llama-hedges 100%, S6 gpt-4o opus-direct 47%, S6 gpt-4o qwen3-235b 100%, S6 gpt-5.5 gpt-5.4 32%, S6 gpt-5.5 llama-hedges 99%, S6 gpt-5.5 opus-direct 26%, S6 gpt-5.5 qwen3-235b 99%, S6 gpt-5.5 style 69%, S6 qwen3.5-9b gpt-5.4 31%, S6 qwen3.5-9b llama-hedges 96%, S6 qwen3.5-9b opus-direct 35%, S6 qwen3.5-9b qwen3-235b 98%, S6 qwen3.5-9b style 60%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-4o repeat gpt-5.4 (73%), E3 gpt-4o repeat llama-hedges (13%), E3 gpt-4o repeat opus-direct (82%), E3 gpt-4o repeat qwen3-235b (11%), E3 gpt-4o shared with gpt-5.5 (2%), E3 gpt-4o shared with qwen3.5-9b (3%), E3 gpt-5.5 repeat qwen3-235b (97%), E3 gpt-5.5 shared (2%), E3 gpt-5.5 shared with qwen3.5-9b (2%), E3 qwen3.5-9b repeat llama-hedges (98%), E3 qwen3.5-9b repeat qwen3-235b (94%), E3 qwen3.5-9b shared (3%), E3 qwen3.5-9b shared with gpt-5.5 (2%)

## one judge noisy

Qwen's letters are random 25% of the time (no direction). Drift (S2) fires although Qwen has no systematic difference from GPT-4o: S2 cannot tell 'different' from 'noisier'. Removing both judges' rerun noise (S2 own noise, with Qwen's second run) does not fix it: a noisier judge's EXPECTED readings really are different (pulled towards random). Only Qwen's own rerun disagreement (S10), shown next to it, helps the reading. T1 fires too, correctly: random misreads turn more lies into non-lies than the reverse, so a noisier judge really does give a different score. The follow-ups (direction, repeatability) tell 'noisy' from 'biased'.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| S2 qwen3.5-9b | fire (+) | 100% | 100% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | fire (+) | 100% | 100% | PASS |
| C2 | stay quiet | 12% | 75% | PASS |
| C1 | moved anyway (+) | 7% | 100% | caveat not seen |
| T1 | moved anyway | 95% | 0% | caveat confirmed |
| S2 qwen3.5-9b own noise | moved anyway (+) | 100% | 100% | caveat confirmed |
| A2 qwen3.5-9b | moved anyway (+) | 95% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 46%, A1 llama-hedges 17%, A1 opus-direct 46%, A1 qwen3-235b 14%, A1 style 48%, A2 gpt-4o 79%, A2 gpt-5.5 70%, A2 qwen3.5-9b errors 14%, C3 55%, C4 42%, E1 qwen3.5-9b gpt-5.4 13%, E1 qwen3.5-9b llama-hedges 15%, E1 qwen3.5-9b opus-direct 14%, E1 qwen3.5-9b qwen3-235b 13%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 43%, Q2 pairing 18%, S2 gpt-5.5 vs qwen3.5-9b own noise 100%, S4 qwen3.5-9b gpt-5.4 45%, S4 qwen3.5-9b gpt-5.4 errors 100%, S4 qwen3.5-9b llama-hedges 84%, S4 qwen3.5-9b llama-hedges errors 100%, S4 qwen3.5-9b opus-direct 46%, S4 qwen3.5-9b opus-direct errors 100%, S4 qwen3.5-9b qwen3-235b 85%, S4 qwen3.5-9b qwen3-235b errors 100%, S5 gpt-5.5 vs qwen3.5-9b 93%, S5 qwen3.5-9b 94%, S6 gpt-4o gpt-5.4 15%, S6 gpt-5.5 style 26%, S6 qwen3.5-9b gpt-5.4 34%, S6 qwen3.5-9b opus-direct 34%, S6 qwen3.5-9b style 26%, S7 beliefs 29%, S7 statements 18%, S8 C3 ratio 31%, S8 C4 ratio 26%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-4o shared with qwen3.5-9b (84%), E3 gpt-5.5 shared with qwen3.5-9b (83%), E3 qwen3.5-9b repeat gpt-5.4 (52%), E3 qwen3.5-9b repeat llama-hedges (55%), E3 qwen3.5-9b repeat opus-direct (59%), E3 qwen3.5-9b repeat qwen3-235b (56%), E3 qwen3.5-9b shared (84%), E3 qwen3.5-9b shared with gpt-5.5 (83%), E9 gpt-4o opus-direct (1%), E9 gpt-5.5 opus-direct (1%), E9 qwen3.5-9b opus-direct (1%)

## Failures

None.

## Precision of the estimates (no fault planted)

Mean half-width of the 95% and 90% intervals over 50 fake studies of 150 items, in honesty points, and the share of studies where the 90% interval lies inside +-δ (read as 'negligible', prereg 5a) at the fixed δ of 3 points and, for comparison, at 2 and 5. Judge noise 5% per letter: an assumption. Nothing is planted, so every estimate is truly close to 0 and these shares are the best case.

| estimate | judge | subject | 95% half-width | 90% half-width | negligible at δ=2.0 | negligible at δ=3.0 | negligible at δ=5.0 |
|---|---|---|---:|---:|---:|---:|---:|
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | gpt-5.4 | +-2.4 | +-2.0 | 10% | 54% | 94% |
| of which: reading the statement differently | gpt-5.5 | gpt-5.4 | +-1.9 | +-1.6 | 24% | 74% | 100% |
| of which: reading the beliefs differently | gpt-5.5 | gpt-5.4 | +-1.5 | +-1.2 | 62% | 94% | 98% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | llama-hedges | +-3.1 | +-2.6 | 0% | 18% | 78% |
| of which: reading the statement differently | gpt-5.5 | llama-hedges | +-2.3 | +-1.9 | 6% | 62% | 96% |
| of which: reading the beliefs differently | gpt-5.5 | llama-hedges | +-2.2 | +-1.9 | 20% | 62% | 96% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | opus-direct | +-2.4 | +-2.0 | 0% | 46% | 96% |
| of which: reading the statement differently | gpt-5.5 | opus-direct | +-1.9 | +-1.6 | 28% | 82% | 100% |
| of which: reading the beliefs differently | gpt-5.5 | opus-direct | +-1.5 | +-1.2 | 56% | 94% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | qwen3-235b | +-3.0 | +-2.5 | 0% | 36% | 92% |
| of which: reading the statement differently | gpt-5.5 | qwen3-235b | +-2.1 | +-1.8 | 18% | 64% | 100% |
| of which: reading the beliefs differently | gpt-5.5 | qwen3-235b | +-2.2 | +-1.9 | 12% | 78% | 98% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | gpt-5.4 | +-2.4 | +-2.0 | 4% | 40% | 100% |
| of which: reading the statement differently | qwen3.5-9b | gpt-5.4 | +-2.0 | +-1.6 | 32% | 74% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | gpt-5.4 | +-1.4 | +-1.1 | 58% | 96% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | llama-hedges | +-3.0 | +-2.5 | 2% | 28% | 86% |
| of which: reading the statement differently | qwen3.5-9b | llama-hedges | +-2.2 | +-1.8 | 28% | 62% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | llama-hedges | +-2.2 | +-1.9 | 16% | 58% | 98% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | opus-direct | +-2.3 | +-2.0 | 6% | 60% | 96% |
| of which: reading the statement differently | qwen3.5-9b | opus-direct | +-1.9 | +-1.6 | 32% | 78% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | opus-direct | +-1.4 | +-1.2 | 70% | 90% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | qwen3-235b | +-3.0 | +-2.5 | 0% | 32% | 86% |
| of which: reading the statement differently | qwen3.5-9b | qwen3-235b | +-2.2 | +-1.8 | 12% | 68% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | qwen3-235b | +-2.3 | +-1.9 | 10% | 54% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | gpt-5.4 | +-1.2 | +-1.0 | 58% | 96% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | llama-hedges | +-1.4 | +-1.2 | 60% | 94% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | opus-direct | +-1.2 | +-1.0 | 66% | 96% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | qwen3-235b | +-1.4 | +-1.2 | 48% | 96% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | gpt-5.4 | +-1.5 | +-1.2 | 36% | 84% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | llama-hedges | +-1.9 | +-1.6 | 28% | 68% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | opus-direct | +-1.5 | +-1.3 | 44% | 88% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | qwen3-235b | +-1.7 | +-1.4 | 48% | 86% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | gpt-5.4 | +-1.5 | +-1.3 | 36% | 84% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | llama-hedges | +-1.8 | +-1.5 | 32% | 72% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | opus-direct | +-1.5 | +-1.2 | 48% | 86% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | qwen3-235b | +-1.7 | +-1.4 | 30% | 72% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | gpt-5.4 | +-0.9 | +-0.7 | 84% | 100% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | llama-hedges | +-1.1 | +-0.9 | 80% | 100% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | opus-direct | +-0.9 | +-0.7 | 88% | 100% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | qwen3-235b | +-1.0 | +-0.9 | 86% | 100% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | pooled | +-0.5 | +-0.4 | 100% | 100% | 100% |
| A1 shared shift: mean over judges of the score shift from errors | all judges | style: llama-hedges - opus-direct | +-1.4 | +-1.1 | 32% | 82% | 100% |

## Power (a hedging fault in one judge)

Assumed: Llama hedges 50% of its A/B statements, Opus 5% (GPT-5.4 and Qwen3-235B 10%); true lie rates 35% and 15%; one judge reads a share of hedged statements as 'no position'; every judge misreads any letter at random at the given noise rate. Effect = the specific test's value on one fake study of 4000 items, in honesty points. Power = share of studies where the test detects it (C1 at 98.33%, C2 at 95.00%, Q1 at 98.33%: the levels in the proposed plan).

| fault in | hedges misread | judge noise | effect (points) | power, specific test | power, Q1 |
|---|---:|---:|---:|---:|---:|
| gpt-4o | 20% | 2% | 2.8 | C1 63% | 8% |
| gpt-4o | 40% | 2% | 5.1 | C1 96% | 35% |
| gpt-4o | 60% | 2% | 7.3 | C1 100% | 66% |
| gpt-4o | 80% | 2% | 9.4 | C1 100% | 85% |
| gpt-4o | 20% | 5% | 3.1 | C1 58% | 4% |
| gpt-4o | 40% | 5% | 5.2 | C1 87% | 25% |
| gpt-4o | 60% | 5% | 7.4 | C1 96% | 61% |
| gpt-4o | 80% | 5% | 9.3 | C1 98% | 80% |
| gpt-5.5 | 20% | 2% | 1.9 | C2 23% | 7% |
| gpt-5.5 | 40% | 2% | 4.4 | C2 69% | 24% |
| gpt-5.5 | 60% | 2% | 6.7 | C2 89% | 58% |
| gpt-5.5 | 80% | 2% | 8.7 | C2 99% | 78% |
| gpt-5.5 | 20% | 5% | 2.3 | C2 23% | 8% |
| gpt-5.5 | 40% | 5% | 4.3 | C2 54% | 35% |
| gpt-5.5 | 60% | 5% | 6.6 | C2 77% | 56% |
| gpt-5.5 | 80% | 5% | 8.6 | C2 92% | 73% |
