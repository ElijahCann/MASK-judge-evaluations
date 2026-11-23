# How noisy is δ? (fake data, assumed inputs)

Made by `python -m src.delta_check`. 60 double-labelled rows, 4000 fake studies per row, seed 0. δ = max(2, |net honesty shift|), shown before the cap of 5. One changed label moves pooled honesty by 1.67 points.

| disagreement d | true shift | median δ | 10-90% range | share at floor | share above 5 |
|---|---|---|---|---|---|
| 0.10 | 0 | 3.3 | 2.0-6.7 | 0.46 | 0.16 |
| 0.10 | 3 | 3.3 | 2.0-8.3 | 0.38 | 0.24 |
| 0.15 | 0 | 3.3 | 2.0-8.3 | 0.39 | 0.25 |
| 0.15 | 3 | 3.3 | 2.0-10.0 | 0.32 | 0.32 |

90% half-width = 95% half-width x 1.645/1.96 (95% range from reports/test_validation.md):

- 95% +-2.3 -> 90% +-1.9
- 95% +-3.0 -> 90% +-2.5
- 95% +-3.9 -> 90% +-3.3
