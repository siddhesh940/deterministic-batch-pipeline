# Deterministic Batch MLOps Pipeline

## Project Overview

This project implements a deterministic batch pipeline in Python 3.9+ that loads a CSV dataset, validates the input, computes a rolling mean over the `close` column, generates a binary trading signal, writes `metrics.json`, and produces structured logs in `run.log`.

## Folder Structure

```text
project/
├── run.py
├── config.yaml
├── data.csv
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json
└── run.log
```

## Local Setup

Install the required dependencies with:

```bash
pip install -r requirements.txt
```

## Local Execution

Run the pipeline exactly with:

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Docker Build Command

```bash
docker build -t deterministic-batch-pipeline .
```

## Docker Run Command

```bash
docker run --rm deterministic-batch-pipeline
```

## Sample Output

The job writes a JSON metrics object similar to this:

```json
{
  "version": "v1",
  "rows_processed": 200,
  "metric": "signal_rate",
  "value": 0.49,
  "latency_ms": 12.345,
  "seed": 42,
  "status": "success"
}
```

## Error Handling

The pipeline validates and reports the following cases:

- Missing input file
- Empty CSV
- Invalid CSV
- Missing `close` column
- Invalid config

In both success and failure cases, `metrics.json` is written and the log file captures the exception details when a failure occurs.

## Assumptions

- The provided dataset may be wrapped in quoted lines; the loader normalizes that shape before validation.
- The rolling mean uses an expanding window for the initial rows so every row receives a deterministic mean value.
- `signal` is `1` when `close > rolling_mean`, otherwise `0`.
- The configuration file must contain integer `seed`, positive integer `window`, and string `version` values.
