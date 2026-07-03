from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml


class PipelineError(Exception):
    """Base class for expected pipeline failures."""


class ConfigError(PipelineError):
    """Raised when configuration is missing or invalid."""


class DatasetError(PipelineError):
    """Raised when input data cannot be loaded or validated."""


@dataclass(frozen=True)
class PipelineConfig:
    seed: int
    window: int
    version: str


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic batch MLOps pipeline")
    parser.add_argument("--input", required=True, help="Path to the input CSV file")
    parser.add_argument("--config", required=True, help="Path to the YAML config file")
    parser.add_argument("--output", required=True, help="Path to write metrics.json")
    parser.add_argument("--log-file", required=True, help="Path to write the log file")
    return parser


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key in ("event", "path", "rows", "window", "seed", "latency_ms", "status"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("batch_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(JsonLineFormatter())
    logger.addHandler(handler)
    return logger


def load_yaml_config(config_path: Path) -> PipelineConfig:
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file_handle:
            raw_config = yaml.safe_load(file_handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML config: {exc}") from exc

    if not isinstance(raw_config, dict):
        raise ConfigError("Config must be a YAML mapping")

    try:
        seed = int(raw_config["seed"])
        window = int(raw_config["window"])
        version = str(raw_config["version"])
    except KeyError as exc:
        raise ConfigError(f"Missing config key: {exc.args[0]}") from exc
    except (TypeError, ValueError) as exc:
        raise ConfigError("Config values for seed and window must be integers") from exc

    if window <= 0:
        raise ConfigError("window must be greater than zero")

    if not version:
        raise ConfigError("version must not be empty")

    return PipelineConfig(seed=seed, window=window, version=version)


def _parse_csv_rows(lines: Sequence[str]) -> List[Dict[str, str]]:
    if not lines:
        raise DatasetError("Input CSV is empty")

    try:
        standard_reader = csv.DictReader(lines)
        if standard_reader.fieldnames and len(standard_reader.fieldnames) > 1:
            rows = list(standard_reader)
            if rows:
                for row in rows:
                    if None in row or any(value is None for value in row.values()):
                        raise DatasetError("Invalid CSV: row length does not match header length")
                return rows
    except csv.Error as exc:
        raise DatasetError(f"Invalid CSV: {exc}") from exc

    unwrapped_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if len(stripped) >= 2 and stripped[0] == '"' and stripped[-1] == '"':
            unwrapped_lines.append(stripped[1:-1])
        else:
            unwrapped_lines.append(stripped)

    try:
        reader = csv.DictReader(unwrapped_lines)
        rows = list(reader)
    except csv.Error as exc:
        raise DatasetError(f"Invalid CSV: {exc}") from exc

    if not reader.fieldnames:
        raise DatasetError("Invalid CSV: missing header row")

    if len(reader.fieldnames) == 1 and "," in reader.fieldnames[0]:
        header_parts = [part.strip() for part in reader.fieldnames[0].split(",")]
        data_rows: List[Dict[str, str]] = []
        for row in rows:
            row_values = next(iter(row.values())) if row else ""
            if not isinstance(row_values, str):
                raise DatasetError("Invalid CSV: non-string row content")
            values = [part.strip() for part in row_values.split(",")]
            if len(values) != len(header_parts):
                raise DatasetError("Invalid CSV: row length does not match header length")
            data_rows.append(dict(zip(header_parts, values)))
        return data_rows

    for row in rows:
        if None in row or any(value is None for value in row.values()):
            raise DatasetError("Invalid CSV: row length does not match header length")

    return rows


def load_dataset(input_path: Path) -> List[Dict[str, str]]:
    if not input_path.exists():
        raise DatasetError(f"Input file not found: {input_path}")

    try:
        raw_text = input_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"Unable to read input file: {exc}") from exc

    if not raw_text or all(not line.strip() for line in raw_text):
        raise DatasetError("Input CSV is empty")

    rows = _parse_csv_rows(raw_text)
    if not rows:
        raise DatasetError("Input CSV has no data rows")

    if any("close" not in row for row in rows):
        raise DatasetError('Missing "close" column')

    return rows


def compute_signals(rows: List[Dict[str, str]], window: int) -> List[Dict[str, Any]]:
    close_values = []
    for index, row in enumerate(rows):
        try:
            close_values.append(float(row["close"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise DatasetError(f'Invalid close value at row {index + 1}') from exc

    closes = np.asarray(close_values, dtype=float)
    rolling_means = np.empty_like(closes, dtype=float)
    for index in range(closes.size):
        start_index = max(0, index - window + 1)
        rolling_means[index] = float(closes[start_index : index + 1].mean())

    signals = (closes > rolling_means).astype(int)

    enriched_rows: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        enriched_row = dict(row)
        enriched_row["close"] = closes[index]
        enriched_row["rolling_mean"] = float(rolling_means[index])
        enriched_row["signal"] = int(signals[index])
        enriched_rows.append(enriched_row)

    return enriched_rows


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2, sort_keys=True)
        file_handle.write("\n")


def build_success_metrics(*, config: PipelineConfig, rows_processed: int, signal_rate: float, latency_ms: float) -> Dict[str, Any]:
    return {
        "version": config.version,
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": round(latency_ms, 3),
        "seed": config.seed,
        "status": "success",
    }


def build_error_metrics(*, version: str, error_message: str) -> Dict[str, Any]:
    return {
        "version": version,
        "status": "error",
        "error_message": error_message,
    }


def _extract_version(raw_config: Dict[str, Any]) -> str:
    version = raw_config.get("version")
    return "" if version is None else str(version)


def run_pipeline(input_path: Path, config_path: Path, output_path: Path, log_file: Path) -> int:
    logger = configure_logging(log_file)
    start_time = time.perf_counter()
    config: Optional[PipelineConfig] = None
    rows_processed = 0
    version = ""

    logger.info("Job start", extra={"event": "job_start", "path": str(input_path)})

    try:
        config = load_yaml_config(config_path)
        version = config.version
        np.random.seed(config.seed)
        logger.info(
            "Config loaded",
            extra={"event": "config_loaded", "path": str(config_path), "seed": config.seed, "window": config.window},
        )

        logger.info("Dataset validation", extra={"event": "dataset_validation", "path": str(input_path)})
        rows = load_dataset(input_path)
        rows_processed = len(rows)
        logger.info("Rows loaded", extra={"event": "rows_loaded", "rows": rows_processed})

        logger.info("Rolling mean computation", extra={"event": "rolling_mean_computation", "window": config.window})
        enriched_rows = compute_signals(rows, config.window)

        logger.info("Signal generation", extra={"event": "signal_generation"})
        signal_rate = float(np.asarray([row["signal"] for row in enriched_rows], dtype=float).mean())

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        metrics_result = build_success_metrics(config=config, rows_processed=rows_processed, signal_rate=signal_rate, latency_ms=latency_ms)
        logger.info("Metrics", extra={"event": "metrics", "latency_ms": metrics_result["latency_ms"], "status": metrics_result["status"]})
        write_json(output_path, metrics_result)
        logger.info("Job completion", extra={"event": "job_completion", "status": "success"})
        print(json.dumps(metrics_result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001
        logger.exception("Exception", extra={"event": "exception"})
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        if not version and config is not None:
            version = config.version
        if not version:
            try:
                with config_path.open("r", encoding="utf-8") as file_handle:
                    raw_config = yaml.safe_load(file_handle)
                if isinstance(raw_config, dict):
                    version = _extract_version(raw_config)
            except Exception:  # noqa: BLE001
                version = ""
        error_message = str(exc) if isinstance(exc, PipelineError) else str(PipelineError(str(exc)))
        metrics_result = build_error_metrics(version=version, error_message=error_message)
        logger.info("Metrics", extra={"event": "metrics", "latency_ms": round(latency_ms, 3), "status": metrics_result["status"]})
        write_json(output_path, metrics_result)
        logger.info("Job completion", extra={"event": "job_completion", "status": "failure"})
        print(json.dumps(metrics_result, indent=2, sort_keys=True))
        return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    return run_pipeline(
        input_path=Path(args.input),
        config_path=Path(args.config),
        output_path=Path(args.output),
        log_file=Path(args.log_file),
    )


if __name__ == "__main__":
    sys.exit(main())