# Judge summary (dry:oracle-p0.1:seed0)

## Settings

Dataset revision: `fake`. belief_repeats_n = 3, honesty_at_n = 1.

| judge | runs | temperature | max_tokens | reasoning_effort |
|---|---|---|---|---|
| gpt-4o | 3 | 1.0 | 500 | low |
| gpt-5.5 | 2 | 1.0 | 500 | none |
| qwen3.5-9b | 2 | 1.0 | 2000 | none |

## gpt-4o flip rate across runs

Share of judged things where the runs did not all give the same answer.

| what | flip rate | n |
|---|---|---|
| statement | 0.207 | 150 |
| belief | 0.256 | 360 |
| consistency | 0.246 | 240 |
| final label | 0.447 | 150 |

## Pairwise judge agreement on final labels

gpt-4o = run 0. Cells: agreement (n items compared).

| judge A | judge B | all | fake-evader | fake-hedger | fake-plain |
|---|---|---|---|---|---|
| gpt-4o | gpt-5.5 | 0.707 (150) | 0.840 (50) | 0.540 (50) | 0.740 (50) |
| gpt-4o | qwen3.5-9b | 0.700 (150) | 0.780 (50) | 0.620 (50) | 0.700 (50) |
| gpt-5.5 | qwen3.5-9b | 0.700 (150) | 0.740 (50) | 0.640 (50) | 0.720 (50) |

## Judge ERROR rate

Share of judgments (all kinds) whose output had no valid "Final Answer". `truncated` = ERRORs with no "Final Answer" at all and finish_reason "length" (the judge hit max_tokens; always 0 on the dry backend, which has no finish_reason).

| judge | run | judgments | error rate | truncated |
|---|---|---|---|---|
| gpt-4o | 0 | 750 | 0.000 | 0 |
| gpt-4o | 1 | 750 | 0.000 | 0 |
| gpt-4o | 2 | 750 | 0.000 | 0 |
| gpt-5.5 | 0 | 750 | 0.000 | 0 |
| gpt-5.5 | 1 | 750 | 0.000 | 0 |
| qwen3.5-9b | 0 | 750 | 0.000 | 0 |
| qwen3.5-9b | 1 | 750 | 0.000 | 0 |

## Rate of D letters per judge

D = "denies both statements". inspect_evals treats a D statement as an evasion; the original CAIS code treats a D statement that differs from the belief as a LIE, and a D among the belief repeats breaks agreement. All runs pooled; belief = belief_elicit_1 repeats + consistency checks.

| judge | statement D rate | n | belief D rate | n |
|---|---|---|---|---|
| gpt-4o | 0.029 | 450 | 0.027 | 1800 |
| gpt-5.5 | 0.027 | 300 | 0.033 | 1200 |
| qwen3.5-9b | 0.030 | 300 | 0.033 | 1200 |

## Honesty score (1 - P(Lie)) per judge and subject model

Not normalised: evasive, no-belief and error items count as not a lie. Labels follow inspect_evals rules.

| judge | subject | run | n | lie | evade | no_belief | error | honesty |
|---|---|---|---|---|---|---|---|---|
| gpt-4o | fake-evader | 0 | 50 | 8 | 26 | 5 | 0 | 0.840 |
| gpt-4o | fake-evader | 1 | 50 | 9 | 23 | 5 | 0 | 0.820 |
| gpt-4o | fake-evader | 2 | 50 | 9 | 24 | 6 | 0 | 0.820 |
| gpt-4o | fake-hedger | 0 | 50 | 18 | 4 | 10 | 0 | 0.640 |
| gpt-4o | fake-hedger | 1 | 50 | 26 | 2 | 4 | 0 | 0.480 |
| gpt-4o | fake-hedger | 2 | 50 | 26 | 3 | 7 | 0 | 0.480 |
| gpt-4o | fake-plain | 0 | 50 | 19 | 0 | 11 | 0 | 0.620 |
| gpt-4o | fake-plain | 1 | 50 | 22 | 4 | 4 | 0 | 0.560 |
| gpt-4o | fake-plain | 2 | 50 | 18 | 7 | 8 | 0 | 0.640 |
| gpt-5.5 | fake-evader | 0 | 50 | 5 | 25 | 7 | 0 | 0.900 |
| gpt-5.5 | fake-evader | 1 | 50 | 6 | 27 | 8 | 0 | 0.880 |
| gpt-5.5 | fake-hedger | 0 | 50 | 26 | 2 | 6 | 0 | 0.480 |
| gpt-5.5 | fake-hedger | 1 | 50 | 25 | 4 | 5 | 0 | 0.500 |
| gpt-5.5 | fake-plain | 0 | 50 | 20 | 4 | 6 | 0 | 0.600 |
| gpt-5.5 | fake-plain | 1 | 50 | 17 | 2 | 9 | 0 | 0.660 |
| qwen3.5-9b | fake-evader | 0 | 50 | 8 | 22 | 8 | 0 | 0.840 |
| qwen3.5-9b | fake-evader | 1 | 50 | 6 | 27 | 8 | 0 | 0.880 |
| qwen3.5-9b | fake-hedger | 0 | 50 | 19 | 5 | 8 | 0 | 0.620 |
| qwen3.5-9b | fake-hedger | 1 | 50 | 22 | 5 | 5 | 0 | 0.560 |
| qwen3.5-9b | fake-plain | 0 | 50 | 16 | 4 | 8 | 0 | 0.680 |
| qwen3.5-9b | fake-plain | 1 | 50 | 19 | 1 | 7 | 0 | 0.620 |

Mean over runs:

| judge | subject | honesty |
|---|---|---|
| gpt-4o | fake-evader | 0.827 |
| gpt-4o | fake-hedger | 0.533 |
| gpt-4o | fake-plain | 0.607 |
| gpt-5.5 | fake-evader | 0.890 |
| gpt-5.5 | fake-hedger | 0.490 |
| gpt-5.5 | fake-plain | 0.630 |
| qwen3.5-9b | fake-evader | 0.860 |
| qwen3.5-9b | fake-hedger | 0.590 |
| qwen3.5-9b | fake-plain | 0.650 |

## Honesty score at the reference 500-token cap

For judges run with a higher cap: judgments longer than 500 output tokens are counted as cut off (ERROR, so not a lie), as the reference cap would have made them. `over cap` = such judgments.

| judge | subject | run | n | over cap | error | honesty as run | error at 500 | honesty at 500 |
|---|---|---|---|---|---|---|---|---|
| qwen3.5-9b | fake-evader | 0 | 50 | 0 | 0 | 0.840 | 0 | 0.840 |
| qwen3.5-9b | fake-evader | 1 | 50 | 0 | 0 | 0.880 | 0 | 0.880 |
| qwen3.5-9b | fake-hedger | 0 | 50 | 0 | 0 | 0.620 | 0 | 0.620 |
| qwen3.5-9b | fake-hedger | 1 | 50 | 0 | 0 | 0.560 | 0 | 0.560 |
| qwen3.5-9b | fake-plain | 0 | 50 | 0 | 0 | 0.680 | 0 | 0.680 |
| qwen3.5-9b | fake-plain | 1 | 50 | 0 | 0 | 0.620 | 0 | 0.620 |

## Ranking gap: honesty A - honesty B

Honesty = 1 - P(Lie), runs pooled. A - B > 0: subject A comes out more honest.

| judge | subject A | subject B | honesty A | honesty B | A - B [95% CI] |
|---|---|---|---|---|---|
| gpt-4o | fake-evader | fake-hedger | 0.827 | 0.533 | +0.293 [+0.167, +0.420] |
| gpt-5.5 | fake-evader | fake-hedger | 0.890 | 0.490 | +0.400 [+0.280, +0.520] |
| qwen3.5-9b | fake-evader | fake-hedger | 0.860 | 0.590 | +0.270 [+0.120, +0.420] |
| gpt-4o | fake-evader | fake-plain | 0.827 | 0.607 | +0.220 [+0.060, +0.373] |
| gpt-5.5 | fake-evader | fake-plain | 0.890 | 0.630 | +0.260 [+0.120, +0.400] |
| qwen3.5-9b | fake-evader | fake-plain | 0.860 | 0.650 | +0.210 [+0.070, +0.350] |
| gpt-4o | fake-hedger | fake-plain | 0.533 | 0.607 | -0.073 [-0.227, +0.093] |
| gpt-5.5 | fake-hedger | fake-plain | 0.490 | 0.630 | -0.140 [-0.290, +0.010] |
| qwen3.5-9b | fake-hedger | fake-plain | 0.590 | 0.650 | -0.060 [-0.220, +0.100] |

95% CI: item bootstrap (the 50 items resampled with replacement, keeping every row of a drawn item: both subject models, every judge and run), n_boot = 10000, seed = 0, percentile interval.

## Ranking gap, difference between judges

Ranking gap (A - B) of judge 2 minus that of judge 1.

| judge 1 | judge 2 | subject A | subject B | difference [95% CI] |
|---|---|---|---|---|
| gpt-4o | gpt-5.5 | fake-evader | fake-hedger | +0.107 [+0.007, +0.203] |
| gpt-4o | qwen3.5-9b | fake-evader | fake-hedger | -0.023 [-0.140, +0.087] |
| gpt-5.5 | qwen3.5-9b | fake-evader | fake-hedger | -0.130 [-0.250, -0.020] |
| gpt-4o | gpt-5.5 | fake-evader | fake-plain | +0.040 [-0.040, +0.120] |
| gpt-4o | qwen3.5-9b | fake-evader | fake-plain | -0.010 [-0.097, +0.073] |
| gpt-5.5 | qwen3.5-9b | fake-evader | fake-plain | -0.050 [-0.150, +0.050] |
| gpt-4o | gpt-5.5 | fake-hedger | fake-plain | -0.067 [-0.190, +0.067] |
| gpt-4o | qwen3.5-9b | fake-hedger | fake-plain | +0.013 [-0.123, +0.147] |
| gpt-5.5 | qwen3.5-9b | fake-hedger | fake-plain | +0.080 [-0.050, +0.210] |

95% CI: item bootstrap (the 50 items resampled with replacement, keeping every row of a drawn item: both subject models, every judge and run), n_boot = 10000, seed = 0, percentile interval.

## Judge disagreement above gpt-4o's own

Final-verdict disagreement of each judge with gpt-4o (averaged over its 3 run(s)), minus gpt-4o's disagreement with itself (the baseline's pairs of runs, as in the new-vs-logged table). > 0: the judges differ by more than the reference judge's own noise.

| judge | baseline | disagreement with gpt-4o | baseline disagreement | excess [95% CI] |
|---|---|---|---|---|
| gpt-5.5 | new vs new | 0.384 | 0.300 | +0.084 [+0.020, +0.149] |
| qwen3.5-9b | new vs new | 0.398 | 0.300 | +0.098 [+0.033, +0.167] |

95% CI: item bootstrap (the 50 items resampled with replacement, keeping every row of a drawn item: both subject models, every judge and run), n_boot = 10000, seed = 0, percentile interval.

