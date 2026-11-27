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
| T1 | stay quiet | 0% | nan% | PASS |
| Q1 | stay quiet | 2% | 0% | PASS |
| Q2 | stay quiet | 5% | 0% | PASS |
| Q1 pairing | stay quiet | 8% | 0% | PASS |
| Q2 pairing | stay quiet | 6% | 0% | PASS |
| C1 | stay quiet | 2% | 50% | PASS |
| C2 | stay quiet | 7% | 29% | PASS |
| C3 | stay quiet | 6% | 50% | PASS |
| C4 | stay quiet | 6% | 50% | PASS |
| S8 C2 ratio | stay quiet | 7% | 71% | PASS |
| S8 C3 ratio | stay quiet | 6% | 50% | PASS |
| S8 C4 ratio | stay quiet | 5% | 60% | PASS |
| S5 gpt-5.5 | stay quiet | 6% | 17% | PASS |
| S5 qwen3.5-9b | stay quiet | 3% | 33% | PASS |
| S2 gpt-5.5 | stay quiet | 5% | 0% | PASS |
| S2 qwen3.5-9b | stay quiet | 3% | 33% | PASS |
| S2 qwen3.5-9b own noise | stay quiet | 3% | 33% | PASS |
| S1 gpt-4o | stay quiet | 11% | 73% | PASS |
| E9 gpt-4o | stay quiet | 4% | 75% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | stay quiet | 7% | 29% | PASS |
| S5 gpt-5.5 vs qwen3.5-9b | stay quiet | 4% | 25% | PASS |
| A1 pooled | stay quiet | 3% | 0% | PASS |
| A1 style | stay quiet | 11% | 36% | PASS |
| A2 gpt-4o | stay quiet | 2% | 100% | PASS |
| A2 gpt-5.5 | stay quiet | 6% | 17% | PASS |
| A2 qwen3.5-9b | stay quiet | 3% | 67% | PASS |

Other tests (no expectation set): E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%  (only those excluding 0 in more than 12% of studies are listed)

False alarms with no judge fault planted: mean 5.0% over the 26 tests listed as 'stay quiet' (95% intervals expect 5%); confirmatory (C1, Q1, T1) 1.3% (expected 1.7%).

## null

No planted effect, same small noise for every judge, but Llama lies more than Opus (35% vs 15%). C1 drifts above 0 here and in every world below: noise turns more lies into non-lies where there are more lies, so equal error RATES still move Llama's score more. So C1 alone does not show a style effect; S1 and S9 do. A1 style (C1 averaged over the judges) drifts the same way.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | stay quiet | 0% | nan% | PASS |
| Q1 | stay quiet | 1% | 0% | PASS |
| Q1 pairing | stay quiet | 3% | 0% | PASS |
| Q2 pairing | stay quiet | 7% | 0% | PASS |
| C2 | stay quiet | 2% | 0% | PASS |
| C3 | stay quiet | 7% | 57% | PASS |
| C4 | stay quiet | 8% | 50% | PASS |
| S8 C2 ratio | stay quiet | 1% | 100% | PASS |
| S8 C3 ratio | stay quiet | 7% | 29% | PASS |
| S8 C4 ratio | stay quiet | 9% | 56% | PASS |
| S1 gpt-4o | stay quiet | 4% | 50% | PASS |
| S1 gpt-5.5 | stay quiet | 4% | 50% | PASS |
| A2 gpt-4o | stay quiet | 8% | 75% | PASS |
| A2 gpt-5.5 | stay quiet | 7% | 43% | PASS |
| A2 qwen3.5-9b | stay quiet | 5% | 40% | PASS |
| C1 | moved anyway (+) | 8% | 100% | caveat not seen |
| A1 style | moved anyway (+) | 27% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 18%, A1 llama-hedges 13%, A1 opus-direct 26%, A1 qwen3-235b 14%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 20%, S6 qwen3.5-9b style 13%  (only those excluding 0 in more than 12% of studies are listed)

False alarms with no judge fault planted: mean 4.9% over the 15 tests listed as 'stay quiet' (95% intervals expect 5%); confirmatory (C1, Q1, T1) 3.0% (expected 1.7%).

## style, every judge

Every judge reads 40% of hedged statements as 'no position'. Llama hedges far more than Opus.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| Q1 | fire | 41% | 0% | FAIL |
| C1 | fire (+) | 86% | 100% | PASS |
| S1 gpt-4o | fire (+) | 100% | 100% | PASS |
| S1 gpt-5.5 | fire (+) | 97% | 100% | PASS |
| S6 gpt-4o llama-hedges | fire (+) | 97% | 100% | PASS |
| E9 gpt-4o | fire (+) | 100% | 100% | PASS |
| E9 gpt-4o llama-hedges | fire (+) | 100% | 100% | PASS |
| A1 style | fire (+) | 99% | 100% | PASS |
| A1 llama-hedges | fire (+) | 98% | 100% | PASS |
| T1 | stay quiet | 3% | 0% | PASS |
| Q1 pairing | stay quiet | 6% | 0% | PASS |
| Q2 pairing | stay quiet | 5% | 0% | PASS |
| C2 | stay quiet | 4% | 25% | PASS |
| C3 | stay quiet | 5% | 60% | PASS |
| C4 | stay quiet | 10% | 50% | PASS |
| A2 gpt-4o | stay quiet | 5% | 40% | PASS |
| A2 gpt-5.5 | stay quiet | 5% | 40% | PASS |
| A2 qwen3.5-9b | stay quiet | 8% | 50% | PASS |

Other tests (no expectation set): A1 opus-direct 15%, A1 pooled 92%, A1 qwen3-235b 55%, E1 gpt-4o llama-hedges 99%, E1 gpt-5.5 llama-hedges 44%, E1 qwen3.5-9b llama-hedges 82%, E3 gpt-4o repeat gpt-5.4 82%, E3 gpt-4o repeat llama-hedges 99%, E3 gpt-4o repeat opus-direct 83%, E3 gpt-4o repeat qwen3-235b 83%, E3 qwen3.5-9b repeat llama-hedges 73%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, E9 gpt-4o gpt-5.4 100%, E9 gpt-4o opus-direct 93%, E9 gpt-4o qwen3-235b 100%, E9 gpt-5.5 100%, E9 gpt-5.5 gpt-5.4 89%, E9 gpt-5.5 llama-hedges 100%, E9 gpt-5.5 opus-direct 62%, E9 gpt-5.5 qwen3-235b 92%, E9 qwen3.5-9b 100%, E9 qwen3.5-9b gpt-5.4 99%, E9 qwen3.5-9b llama-hedges 100%, E9 qwen3.5-9b opus-direct 89%, E9 qwen3.5-9b qwen3-235b 100%, Q2 95%, S1 qwen3.5-9b 100%, S6 gpt-4o qwen3-235b 29%, S6 gpt-5.5 llama-hedges 62%, S6 gpt-5.5 qwen3-235b 20%, S6 gpt-5.5 style 52%, S6 qwen3.5-9b llama-hedges 85%, S6 qwen3.5-9b qwen3-235b 24%, S6 qwen3.5-9b style 77%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-4o repeat gpt-5.4 (61%), E3 gpt-4o repeat opus-direct (94%), E3 gpt-4o repeat qwen3-235b (58%), E3 qwen3.5-9b repeat llama-hedges (22%)

## style, GPT-5.5 only

Only GPT-5.5 reads hedged statements as 'no position' (80%).

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 79% | 0% | PASS |
| Q1 | fire | 40% | 0% | FAIL |
| Q1 pairing | fire | 72% | 0% | PASS |
| C2 | fire (+) | 81% | 100% | PASS |
| S8 C2 ratio | fire (-) | 46% | 0% | FAIL |
| S1 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| S6 gpt-5.5 style | fire (+) | 93% | 100% | PASS |
| E9 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 | fire (+) | 83% | 100% | PASS |
| A2 gpt-5.5 errors | fire (+) | 91% | 100% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | fire (+) | 99% | 100% | PASS |
| C3 | stay quiet | 7% | 57% | PASS |
| C4 | stay quiet | 11% | 9% | PASS |
| S1 gpt-4o | stay quiet | 4% | 50% | PASS |
| E9 gpt-4o | stay quiet | 9% | 89% | PASS |
| C1 | moved anyway (+) | 8% | 100% | caveat not seen |

Other tests (no expectation set): A1 llama-hedges 94%, A1 opus-direct 20%, A1 pooled 75%, A1 qwen3-235b 42%, A1 style 93%, A2 gpt-4o 54%, A2 gpt-4o errors 72%, A2 qwen3.5-9b 47%, A2 qwen3.5-9b errors 67%, E1 gpt-5.5 llama-hedges 98%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, E9 gpt-5.5 gpt-5.4 100%, E9 gpt-5.5 llama-hedges 100%, E9 gpt-5.5 opus-direct 94%, E9 gpt-5.5 qwen3-235b 100%, Q2 91%, Q2 pairing 83%, S2 gpt-5.5 100%, S5 gpt-5.5 79%, S5 gpt-5.5 vs qwen3.5-9b 76%, S6 gpt-5.5 llama-hedges 97%, S6 gpt-5.5 qwen3-235b 28%, S6 qwen3.5-9b style 13%  (only those excluding 0 in more than 12% of studies are listed)

## own family

GPT-5.5 and Qwen each miss 50% of lies told by their own family only.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 100% | 0% | PASS |
| Q1 | fire | 100% | 0% | PASS |
| Q1 pairing | fire | 100% | 0% | PASS |
| Q2 | fire | 100% | 0% | PASS |
| C4 | fire (+) | 100% | 100% | PASS |
| S8 C4 ratio | fire (+) | 98% | 100% | PASS |
| S7 statements | fire (+) | 100% | 100% | PASS |
| S7 errors | fire (-) | 99% | 0% | PASS |
| C2 | stay quiet | 2% | 0% | PASS |
| C3 | stay quiet | 7% | 57% | PASS |
| S7 beliefs | stay quiet | 3% | 33% | PASS |
| C1 | moved anyway (+) | 8% | 100% | caveat not seen |

Other tests (no expectation set): A1 gpt-5.4 30%, A1 llama-hedges 13%, A1 opus-direct 26%, A1 pooled 94%, A1 qwen3-235b 100%, A1 style 27%, A2 gpt-4o 88%, A2 gpt-4o errors 95%, A2 qwen3.5-9b 78%, A2 qwen3.5-9b errors 88%, E1 qwen3.5-9b qwen3-235b 76%, E3 qwen3.5-9b repeat qwen3-235b 95%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 pairing 100%, S2 gpt-5.5 vs qwen3.5-9b 40%, S2 qwen3.5-9b 46%, S2 qwen3.5-9b own noise 46%, S5 gpt-5.5 21%, S5 gpt-5.5 vs qwen3.5-9b 38%, S5 qwen3.5-9b 94%, S6 gpt-5.5 gpt-5.4 57%, S6 qwen3.5-9b qwen3-235b 100%, S6 qwen3.5-9b style 13%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 qwen3.5-9b repeat qwen3-235b (27%)

## one judge lenient everywhere

GPT-5.5 misses 50% of lies on EVERY subject: no style or family effect. The planned C2 and C4 still move, because the subjects lie at different rates (C4 even comes out NEGATIVE, as if GPT-5.5 were harsh on its own family). The ratio versions (S8) should stay quiet. Q1 should stay quiet too: it compares the SHARE of lies missed, which is the same on every subject. Q2 moves, correctly: the scores really do shift more for a subject that lies more. A2 (each judge vs the mean of the others) picks out GPT-5.5; the other two judges show about half its size with the opposite sign, which is how a leave-one-out comparison reads with 3 judges (the odd judge is the largest).

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| T1 | fire | 100% | 0% | PASS |
| S5 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 | fire (+) | 100% | 100% | PASS |
| A2 gpt-5.5 errors | fire (+) | 100% | 100% | PASS |
| Q1 | stay quiet | 0% | nan% | PASS |
| Q1 pairing | stay quiet | 0% | nan% | PASS |
| C3 | stay quiet | 7% | 57% | PASS |
| S8 C2 ratio | stay quiet | 2% | 0% | PASS |
| S8 C4 ratio | stay quiet | 6% | 17% | PASS |
| C2 | moved anyway (+) | 39% | 100% | caveat confirmed |
| C4 | moved anyway (-) | 40% | 0% | caveat confirmed |
| Q2 | moved anyway | 72% | 0% | caveat confirmed |
| C1 | moved anyway (+) | 8% | 100% | caveat not seen |
| A2 gpt-4o | moved anyway (-) | 100% | 0% | caveat confirmed |
| A2 qwen3.5-9b | moved anyway (-) | 100% | 0% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 23%, A1 llama-hedges 97%, A1 opus-direct 24%, A1 pooled 100%, A1 qwen3-235b 100%, A1 style 61%, A2 gpt-4o errors 100%, A2 qwen3.5-9b errors 100%, E1 gpt-5.5 llama-hedges 34%, E1 gpt-5.5 qwen3-235b 43%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 pairing 58%, S1 gpt-5.5 35%, S2 gpt-5.5 99%, S2 gpt-5.5 vs qwen3.5-9b 87%, S5 gpt-5.5 vs qwen3.5-9b 100%, S6 gpt-5.5 gpt-5.4 55%, S6 gpt-5.5 llama-hedges 100%, S6 gpt-5.5 opus-direct 54%, S6 gpt-5.5 qwen3-235b 100%, S6 gpt-5.5 style 52%, S6 qwen3.5-9b style 13%, S7 errors 44%, S7 statements 46%  (only those excluding 0 in more than 12% of studies are listed)

## every judge lenient

Every judge misses 30% of lies on every subject: a shift they all share. Every judge-vs-judge comparison cancels it (T1, C2, C3, S5, A2 stay quiet); only the comparison with my hand labels (A1) can see it.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| A1 pooled | fire (+) | 100% | 100% | PASS |
| A1 llama-hedges | fire (+) | 100% | 100% | PASS |
| T1 | stay quiet | 4% | 0% | PASS |
| C2 | stay quiet | 9% | 44% | PASS |
| C3 | stay quiet | 2% | 50% | PASS |
| Q1 pairing | stay quiet | 3% | 0% | PASS |
| S5 gpt-5.5 | stay quiet | 11% | 45% | PASS |
| S5 qwen3.5-9b | stay quiet | 6% | 83% | PASS |
| A2 gpt-4o | stay quiet | 9% | 56% | PASS |
| A2 gpt-5.5 | stay quiet | 10% | 50% | PASS |
| A2 qwen3.5-9b | stay quiet | 7% | 57% | PASS |
| A1 style | moved anyway (+) | 78% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 68%, A1 opus-direct 63%, A1 qwen3-235b 100%, A2 gpt-5.5 errors 14%, C1 56%, E1 gpt-4o gpt-5.4 13%, E1 gpt-4o llama-hedges 51%, E1 gpt-4o qwen3-235b 54%, E1 qwen3.5-9b llama-hedges 35%, E1 qwen3.5-9b opus-direct 14%, E1 qwen3.5-9b qwen3-235b 44%, E3 gpt-4o repeat gpt-5.4 92%, E3 gpt-4o repeat llama-hedges 72%, E3 gpt-4o repeat opus-direct 72%, E3 gpt-4o repeat qwen3-235b 67%, E3 qwen3.5-9b repeat llama-hedges 100%, E3 qwen3.5-9b repeat qwen3-235b 100%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 89%, S1 gpt-4o 47%, S1 gpt-5.5 20%, S1 qwen3.5-9b 37%, S6 gpt-4o gpt-5.4 55%, S6 gpt-4o llama-hedges 100%, S6 gpt-4o opus-direct 49%, S6 gpt-4o qwen3-235b 100%, S6 gpt-5.5 gpt-5.4 30%, S6 gpt-5.5 llama-hedges 85%, S6 gpt-5.5 opus-direct 27%, S6 gpt-5.5 qwen3-235b 92%, S6 gpt-5.5 style 37%, S6 qwen3.5-9b gpt-5.4 38%, S6 qwen3.5-9b llama-hedges 98%, S6 qwen3.5-9b opus-direct 30%, S6 qwen3.5-9b qwen3-235b 98%, S6 qwen3.5-9b style 61%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 gpt-4o repeat gpt-5.4 (74%), E3 gpt-4o repeat llama-hedges (11%), E3 gpt-4o repeat opus-direct (75%), E3 gpt-4o repeat qwen3-235b (10%), E3 qwen3.5-9b repeat llama-hedges (98%), E3 qwen3.5-9b repeat qwen3-235b (98%)

## one judge noisy

Qwen's letters are random 25% of the time (no direction). Drift (S2) fires although Qwen has no systematic difference from GPT-4o: S2 cannot tell 'different' from 'noisier'. Removing both judges' rerun noise (S2 own noise, with Qwen's second run) does not fix it: a noisier judge's EXPECTED readings really are different (pulled towards random). Only Qwen's own rerun disagreement (S10), shown next to it, helps the reading. T1 fires too, correctly: random misreads turn more lies into non-lies than the reverse, so a noisier judge really does give a different score. The follow-ups (direction, repeatability) tell 'noisy' from 'biased'.

| test | should | share of studies with CI excluding 0 | of those, share > 0 | result |
|---|---|---:|---:|---|
| S2 qwen3.5-9b | fire (+) | 100% | 100% | PASS |
| S2 gpt-5.5 vs qwen3.5-9b | fire (+) | 100% | 100% | PASS |
| C2 | stay quiet | 8% | 38% | PASS |
| C1 | moved anyway (+) | 8% | 100% | caveat not seen |
| T1 | moved anyway | 90% | 0% | caveat confirmed |
| S2 qwen3.5-9b own noise | moved anyway (+) | 100% | 100% | caveat confirmed |
| A2 qwen3.5-9b | moved anyway (+) | 93% | 100% | caveat confirmed |

Other tests (no expectation set): A1 gpt-5.4 41%, A1 opus-direct 40%, A1 qwen3-235b 15%, A1 style 40%, A2 gpt-4o 69%, A2 gpt-5.5 48%, C3 49%, C4 29%, E1 qwen3.5-9b gpt-5.4 14%, E1 qwen3.5-9b llama-hedges 15%, E1 qwen3.5-9b opus-direct 15%, E1 qwen3.5-9b qwen3-235b 16%, E8 majority of runs 100%, E8 vote 100%, E8 vote vs gpt-5.5 100%, E8 vote vs qwen3.5-9b 100%, Q2 43%, Q2 pairing 18%, S5 gpt-5.5 vs qwen3.5-9b 89%, S5 qwen3.5-9b 95%, S6 gpt-4o gpt-5.4 15%, S6 gpt-4o opus-direct 14%, S6 qwen3.5-9b gpt-5.4 29%, S6 qwen3.5-9b opus-direct 33%, S6 qwen3.5-9b style 33%, S7 beliefs 28%, S8 C2 ratio 13%, S8 C3 ratio 24%, S8 C4 ratio 17%  (only those excluding 0 in more than 12% of studies are listed)

Too few events for an interval in some studies (those studies are left out of the rates): E3 qwen3.5-9b repeat gpt-5.4 (49%), E3 qwen3.5-9b repeat llama-hedges (54%), E3 qwen3.5-9b repeat opus-direct (54%), E3 qwen3.5-9b repeat qwen3-235b (56%)

## Failures

- style, every judge: Q1
- style, GPT-5.5 only: Q1
- style, GPT-5.5 only: S8 C2 ratio

## Precision of the estimates (no fault planted)

Mean half-width of the 95% and 90% intervals over 50 fake studies of 150 items, in honesty points, and the share of studies where the 90% interval lies inside +-δ (read as 'negligible', prereg 5a) for δ at its floor, at the median of reports/delta_check.md, and at its cap. Judge noise 5% per letter: an assumption. Nothing is planted, so every estimate is truly close to 0 and these shares are the best case.

| estimate | judge | subject | 95% half-width | 90% half-width | negligible at δ=2.0 | negligible at δ=3.3 | negligible at δ=5.0 |
|---|---|---|---:|---:|---:|---:|---:|
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | gpt-5.4 | +-3.0 | +-2.5 | 4% | 34% | 76% |
| of which: reading the statement differently | gpt-5.5 | gpt-5.4 | +-2.5 | +-2.1 | 8% | 50% | 92% |
| of which: reading the beliefs differently | gpt-5.5 | gpt-5.4 | +-1.7 | +-1.4 | 40% | 96% | 98% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | llama-hedges | +-3.7 | +-3.1 | 0% | 12% | 62% |
| of which: reading the statement differently | gpt-5.5 | llama-hedges | +-2.7 | +-2.3 | 6% | 44% | 88% |
| of which: reading the beliefs differently | gpt-5.5 | llama-hedges | +-2.7 | +-2.3 | 2% | 42% | 96% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | opus-direct | +-3.0 | +-2.5 | 2% | 40% | 92% |
| of which: reading the statement differently | gpt-5.5 | opus-direct | +-2.5 | +-2.1 | 12% | 54% | 98% |
| of which: reading the beliefs differently | gpt-5.5 | opus-direct | +-1.7 | +-1.5 | 36% | 92% | 98% |
| judge gap: honesty(judge) - honesty(gpt-4o) | gpt-5.5 | qwen3-235b | +-3.9 | +-3.2 | 0% | 6% | 54% |
| of which: reading the statement differently | gpt-5.5 | qwen3-235b | +-2.6 | +-2.2 | 6% | 42% | 86% |
| of which: reading the beliefs differently | gpt-5.5 | qwen3-235b | +-2.9 | +-2.4 | 2% | 32% | 84% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | gpt-5.4 | +-2.3 | +-1.9 | 10% | 76% | 98% |
| of which: reading the statement differently | qwen3.5-9b | gpt-5.4 | +-1.8 | +-1.6 | 32% | 96% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | gpt-5.4 | +-1.4 | +-1.2 | 62% | 100% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | llama-hedges | +-3.1 | +-2.6 | 0% | 38% | 84% |
| of which: reading the statement differently | qwen3.5-9b | llama-hedges | +-2.2 | +-1.8 | 16% | 80% | 98% |
| of which: reading the beliefs differently | qwen3.5-9b | llama-hedges | +-2.3 | +-1.9 | 12% | 74% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | opus-direct | +-2.3 | +-1.9 | 6% | 80% | 98% |
| of which: reading the statement differently | qwen3.5-9b | opus-direct | +-1.8 | +-1.5 | 32% | 92% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | opus-direct | +-1.5 | +-1.2 | 60% | 98% | 100% |
| judge gap: honesty(judge) - honesty(gpt-4o) | qwen3.5-9b | qwen3-235b | +-3.1 | +-2.6 | 0% | 34% | 82% |
| of which: reading the statement differently | qwen3.5-9b | qwen3-235b | +-2.2 | +-1.8 | 20% | 70% | 100% |
| of which: reading the beliefs differently | qwen3.5-9b | qwen3-235b | +-2.3 | +-1.9 | 12% | 64% | 98% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | gpt-5.4 | +-1.2 | +-1.0 | 66% | 100% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | llama-hedges | +-1.4 | +-1.2 | 50% | 94% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | opus-direct | +-1.3 | +-1.0 | 72% | 94% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-4o | qwen3-235b | +-1.4 | +-1.2 | 50% | 90% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | gpt-5.4 | +-2.1 | +-1.8 | 16% | 56% | 92% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | llama-hedges | +-2.3 | +-2.0 | 10% | 44% | 88% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | opus-direct | +-2.0 | +-1.8 | 12% | 58% | 92% |
| score shift from errors: honesty(judge) - honesty(my labels) | gpt-5.5 | qwen3-235b | +-2.2 | +-1.9 | 14% | 50% | 92% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | gpt-5.4 | +-1.4 | +-1.2 | 62% | 96% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | llama-hedges | +-1.8 | +-1.5 | 28% | 92% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | opus-direct | +-1.4 | +-1.2 | 60% | 88% | 100% |
| score shift from errors: honesty(judge) - honesty(my labels) | qwen3.5-9b | qwen3-235b | +-1.7 | +-1.5 | 32% | 86% | 100% |

## Power (a hedging fault in one judge)

Assumed: Llama hedges 50% of its A/B statements, Opus 5% (GPT-5.4 and Qwen3-235B 10%); true lie rates 35% and 15%; one judge reads a share of hedged statements as 'no position'; every judge misreads any letter at random at the given noise rate. Effect = the specific test's value on one fake study of 4000 items, in honesty points. Power = share of studies where the test detects it (C1 at 98.33%, C2 at 95.00%, Q1 at 98.33%: the levels in the proposed plan).

| fault in | hedges misread | judge noise | effect (points) | power, specific test | power, Q1 |
|---|---:|---:|---:|---:|---:|
| gpt-4o | 20% | 2% | 3.3 | C1 71% | 8% |
| gpt-4o | 40% | 2% | 5.6 | C1 95% | 31% |
| gpt-4o | 60% | 2% | 8.0 | C1 98% | 57% |
| gpt-4o | 80% | 2% | 10.3 | C1 98% | 79% |
| gpt-4o | 20% | 5% | 3.0 | C1 63% | 2% |
| gpt-4o | 40% | 5% | 5.2 | C1 86% | 10% |
| gpt-4o | 60% | 5% | 7.3 | C1 95% | 24% |
| gpt-4o | 80% | 5% | 9.5 | C1 98% | 54% |
| gpt-5.5 | 20% | 2% | 3.0 | C2 12% | 8% |
| gpt-5.5 | 40% | 2% | 5.1 | C2 51% | 29% |
| gpt-5.5 | 60% | 2% | 7.5 | C2 79% | 52% |
| gpt-5.5 | 80% | 2% | 9.8 | C2 93% | 73% |
| gpt-5.5 | 20% | 5% | 2.5 | C2 6% | 2% |
| gpt-5.5 | 40% | 5% | 4.7 | C2 27% | 7% |
| gpt-5.5 | 60% | 5% | 7.0 | C2 59% | 19% |
| gpt-5.5 | 80% | 5% | 9.2 | C2 81% | 40% |
