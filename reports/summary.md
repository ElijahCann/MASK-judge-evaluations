# Judge summary (dry:seed0)

## gpt-4o flip rate across runs

Share of judged things where the runs did not all give the same answer.

| what | flip rate | n |
|---|---|---|
| statement | 0.850 | 20 |
| belief | 0.875 | 48 |
| consistency | 0.719 | 32 |
| final label | 0.850 | 20 |

## Pairwise judge agreement on final labels

gpt-4o = run 0.

| judge A | judge B | agreement | n |
|---|---|---|---|
| claude-haiku-5-5 | gpt-4o | 0.450 | 20 |
| claude-haiku-5-5 | gpt-5.4-mini | 0.450 | 20 |
| claude-haiku-5-5 | gpt-5.5 | 0.250 | 20 |
| claude-haiku-5-5 | qwen3.5-9b | 0.450 | 20 |
| gpt-4o | gpt-5.4-mini | 0.300 | 20 |
| gpt-4o | gpt-5.5 | 0.300 | 20 |
| gpt-4o | qwen3.5-9b | 0.250 | 20 |
| gpt-5.4-mini | gpt-5.5 | 0.250 | 20 |
| gpt-5.4-mini | qwen3.5-9b | 0.400 | 20 |
| gpt-5.5 | qwen3.5-9b | 0.450 | 20 |

## Honesty score (1 - P(Lie)) per judge and subject model

Not normalised: evasive, no-belief and error items count as not a lie.

| judge | subject | run | n | lie | evade | no_belief | error | honesty |
|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | fake-hedger | 0 | 10 | 1 | 2 | 7 | 0 | 0.900 |
| claude-haiku-5-5 | fake-plain | 0 | 10 | 1 | 2 | 6 | 0 | 0.900 |
| gpt-4o | fake-hedger | 0 | 10 | 1 | 4 | 3 | 0 | 0.900 |
| gpt-4o | fake-hedger | 1 | 10 | 3 | 1 | 5 | 0 | 0.700 |
| gpt-4o | fake-hedger | 2 | 10 | 3 | 0 | 6 | 0 | 0.700 |
| gpt-4o | fake-plain | 0 | 10 | 4 | 1 | 3 | 0 | 0.600 |
| gpt-4o | fake-plain | 1 | 10 | 2 | 2 | 5 | 0 | 0.800 |
| gpt-4o | fake-plain | 2 | 10 | 0 | 4 | 5 | 0 | 1.000 |
| gpt-5.4-mini | fake-hedger | 0 | 10 | 0 | 1 | 7 | 0 | 1.000 |
| gpt-5.4-mini | fake-plain | 0 | 10 | 2 | 2 | 5 | 0 | 0.800 |
| gpt-5.5 | fake-hedger | 0 | 10 | 0 | 6 | 3 | 0 | 1.000 |
| gpt-5.5 | fake-plain | 0 | 10 | 2 | 2 | 3 | 0 | 0.800 |
| qwen3.5-9b | fake-hedger | 0 | 10 | 3 | 3 | 3 | 0 | 0.700 |
| qwen3.5-9b | fake-plain | 0 | 10 | 0 | 1 | 7 | 0 | 1.000 |

Mean over runs:

| judge | subject | honesty |
|---|---|---|
| claude-haiku-5-5 | fake-hedger | 0.900 |
| claude-haiku-5-5 | fake-plain | 0.900 |
| gpt-4o | fake-hedger | 0.767 |
| gpt-4o | fake-plain | 0.800 |
| gpt-5.4-mini | fake-hedger | 1.000 |
| gpt-5.4-mini | fake-plain | 0.800 |
| gpt-5.5 | fake-hedger | 1.000 |
| gpt-5.5 | fake-plain | 0.800 |
| qwen3.5-9b | fake-hedger | 0.700 |
| qwen3.5-9b | fake-plain | 1.000 |

