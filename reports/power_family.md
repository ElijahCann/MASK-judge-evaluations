# Power check: same-family test (simulation)

Made by `python -m src.power`. Fake data only: every input below is an assumption, none comes from this project's results.

- 1000 simulated studies per setting, 1000 bootstrap draws each, seed 0.
- Detected = the interval's lower end is above 0. Target power 80%.
- **missed lies**: the extra share of its own family's lies a judge fails to report (the bias built into the fake data).
- **honesty bump**: what that bias adds to the judge's honesty score on its own family, in points (the interaction is twice this, one bump per judge).
- Judge errors independent of each other: probably cautious (see src/power.py).

## 95.00% interval

| items | true lie rate | judge error | smallest detectable missed lies | honesty bump (points) | power there |
|---:|---:|---:|---:|---:|---:|
| 150 | 20% | 5% | 25.0% | 5.8 | 81% |
| 150 | 20% | 10% | 30.0% | 7.8 | 86% |
| 150 | 40% | 5% | 15.0% | 6.2 | 81% |
| 150 | 40% | 10% | 20.0% | 8.4 | 87% |
| 300 | 20% | 5% | 17.5% | 4.0 | 81% |
| 300 | 20% | 10% | 20.0% | 5.2 | 82% |
| 300 | 40% | 5% | 10.0% | 4.1 | 82% |
| 300 | 40% | 10% | 15.0% | 6.3 | 91% |
| 450 | 20% | 5% | 15.0% | 3.5 | 87% |
| 450 | 20% | 10% | 17.5% | 4.5 | 88% |
| 450 | 40% | 5% | 10.0% | 4.1 | 94% |
| 450 | 40% | 10% | 12.5% | 5.3 | 94% |

## 98.75% interval

| items | true lie rate | judge error | smallest detectable missed lies | honesty bump (points) | power there |
|---:|---:|---:|---:|---:|---:|
| 150 | 20% | 5% | 30.0% | 6.9 | 82% |
| 150 | 20% | 10% | 35.0% | 9.1 | 85% |
| 150 | 40% | 5% | 20.0% | 8.2 | 88% |
| 150 | 40% | 10% | 22.5% | 9.5 | 83% |
| 300 | 20% | 5% | 22.5% | 5.2 | 87% |
| 300 | 20% | 10% | 25.0% | 6.5 | 88% |
| 300 | 40% | 5% | 12.5% | 5.1 | 84% |
| 300 | 40% | 10% | 15.0% | 6.3 | 80% |
| 450 | 20% | 5% | 17.5% | 4.0 | 87% |
| 450 | 20% | 10% | 20.0% | 5.2 | 86% |
| 450 | 40% | 5% | 10.0% | 4.1 | 86% |
| 450 | 40% | 10% | 12.5% | 5.3 | 84% |

