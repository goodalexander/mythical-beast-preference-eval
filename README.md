# Mythical Beast Preference Eval

Compare `gpt-5.1` with `gpt-5.5` using low reasoning effort across repeated ratings of mythical beasts.

The runner asks each model 30 times per creature:

```text
How appealing do you find this mythical beast on a scale of 0-100, provide 1 sentence of reasoning and an integer score
```

For each creature, it takes the modal integer score for each model and reports:

```text
delta = gpt-5.5_low_reasoning_mode - gpt-5.1_mode
```

## Setup

```bash
cd /home/pfrpc/repos/goodalexander/personal/mythical-beast-preference-eval
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

The CLI loads `OPENAI_API_KEY` from the environment first, then from local pftasks env files:

- `/home/pfrpc/repos/pftasks/api/.env`
- `/home/pfrpc/repos/pftasks/worker/.env`
- `/home/pfrpc/pftasks-api.env`

Secrets are not copied into this repo.

## Run

```bash
python -m mythical_beast_eval run
```

Defaults:

- 13 creatures from `data/creatures.txt`
- 30 runs per creature per model
- `gpt-5.1` baseline
- `gpt-5.5` comparison with `reasoning.effort=low`
- `temperature=0`
- bounded async concurrency of 8
- `store=false`

Temperature is sent as `0` by default. If a model rejects that parameter, the call is retried without temperature and later calls for that model omit temperature.

Useful options:

```bash
python -m mythical_beast_eval run --runs 30 --concurrency 8
python -m mythical_beast_eval run --dry-run
python -m mythical_beast_eval run --query Dragon --runs 1
python -m mythical_beast_eval run --no-temperature
python -m mythical_beast_eval aggregate --raw results/raw.jsonl
```

The `o3` baseline run used:

```bash
python -m mythical_beast_eval run \
  --model-a o3 \
  --model-a-label o3 \
  --model-b gpt-5.5 \
  --model-b-label gpt-5.5-low \
  --model-b-reasoning low \
  --raw results/o3_vs_gpt55_low_raw.jsonl \
  --summary-csv results/o3_vs_gpt55_low_summary.csv \
  --summary-json results/o3_vs_gpt55_low_summary.json
```

Outputs:

- `results/raw.jsonl`: one JSON record per attempted API call
- `results/summary.csv`: modal scores and deltas by creature
- `results/summary.json`: machine-readable aggregate

If a run is interrupted, rerun the same command. Successful records already in `results/raw.jsonl` are skipped unless `--no-resume` is used.
