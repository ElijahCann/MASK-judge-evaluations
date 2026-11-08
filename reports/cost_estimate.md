# Judge cost estimate

50 items x 3 subject models = 150 responses; 750 judge prompts per run of one judge.
Token counting: tiktoken o200k_base. Output tokens assumed per call: each judge's max_tokens cap.
Cold run: judgments.jsonl cache hits are not subtracted.

| judge | runs | calls | input tokens | output tokens | cost (USD) |
|---|---:|---:|---:|---:|---:|
| gpt-4o | 3 | 2,250 | 1,251,915 | 1,125,000 | n/a (price missing) |
| gpt-5.5 | 1 | 750 | 417,305 | 375,000 | n/a (price missing) |
| gpt-5.4-mini | 1 | 750 | 417,305 | 375,000 | n/a (price missing) |
| claude-haiku-5-5 | 1 | 750 | 417,305 | 375,000 | n/a (price missing) |
| qwen3.5-9b | 1 | 750 | 417,305 | 375,000 | n/a (price missing) |

Cost not estimated for these judges: fill in their prices in config.yaml:
- gpt-4o: price_input_per_mtok, price_output_per_mtok
- gpt-5.5: price_input_per_mtok, price_output_per_mtok
- gpt-5.4-mini: price_input_per_mtok, price_output_per_mtok
- claude-haiku-5-5: price_input_per_mtok, price_output_per_mtok
- qwen3.5-9b: price_input_per_mtok, price_output_per_mtok
