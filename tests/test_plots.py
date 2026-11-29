"""src.plots only parses the reports; check the parser on the awkward cases."""
from src.plots import interval, tables

MD = """| test | statistic | estimate [CI] |
|---|---|---|
| E4 x | `P(no belief | j, s)` | 0.069 [0.029, 0.116] |
| S5 y | `H(a) - H(b)` | **+0.031 [+0.006, +0.058]** |
"""


def test_pipes_inside_backticks_do_not_split_cells():
    rows = tables(MD)[0]
    assert rows[0]["statistic"] == "`P(no belief | j, s)`"
    assert interval(rows[0]["estimate [CI]"]) == [0.069, 0.029, 0.116]


def test_interval_ignores_bold_and_signs():
    rows = tables(MD)[0]
    assert interval(rows[1]["estimate [CI]"]) == [0.031, 0.006, 0.058]
