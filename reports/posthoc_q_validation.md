# Post hoc Q1/Q2 check on fake data (src/posthoc_q.py --validate)

40 studies per world, 150 items, 1000 shuffles; share with p < 0.05. Worlds from src/simulate.py (Llama and Qwen subjects lie 35%, the others 15%).

Expected: both nulls quiet (about 5%); 'one judge lenient everywhere' (the same SHARE of lies missed on every subject) moves unstratified Q2 but the stratified Q2 and Q1 stay quiet; the last two worlds plant a subject-specific fault in GPT-5.5, so its tests should fire. With 40 studies a share is rough (about +-7 points near 5%).

| world | Q1 unstratified | Q1 stratified | Q1 GPT-5.5 stratified | Q2 unstratified | Q2 stratified | logistic GPT-5.5 | logistic all judges | interaction additive | interaction additive stratified | interaction logit stratified |
|---|---|---|---|---|---|---|---|---|---|---|
| null, equal lie rates | 8% | 5% | 0% | 10% | 2% | 2% | 0% | 0% | 0% | 5% |
| null | 2% | 8% | 2% | 42% | 2% | 2% | 2% | 15% | 12% | 10% |
| style, GPT-5.5 only | 88% | 32% | 58% | 100% | 30% | 80% | 62% | 88% | 82% | 65% |
| one judge lenient everywhere | 2% | 8% | 0% | 90% | 8% | 2% | 8% | 0% | 0% | 8% |
| GPT-5.5 misses 90% of GPT-5.4's lies | 100% | 60% | 95% | 100% | 38% | 82% | 82% | 100% | 100% | 100% |
