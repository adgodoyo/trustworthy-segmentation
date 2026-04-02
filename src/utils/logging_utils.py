"""Structured logging setup."""
import logging
import json
import sys
from pathlib import Path
from datetime import datetime


class JsonFormatter(logging.Formatter):
    """JSON lines formatter for machine-parseable logs."""
    def format(self, record):
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'module': record.module,
            'message': record.getMessage(),
        }
        if hasattr(record, 'metrics'):
            log_entry['metrics'] = record.metrics
        return json.dumps(log_entry)


def setup_logging(script_name: str, config: dict) -> logging.Logger:
    """Setup structured logging with console and file outputs."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = Path(f'logs/{timestamp}_{script_name}')
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(script_name)
    logger.setLevel(logging.DEBUG)
    logger.handlers = []

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(getattr(logging, config.get('logging', {}).get('level', 'INFO')))
    console.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%H:%M:%S'
    ))
    logger.addHandler(console)

    if config.get('logging', {}).get('log_to_file', True):
        fh = logging.FileHandler(log_dir / 'run.jsonl')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(JsonFormatter())
        logger.addHandler(fh)

    logger.log_dir = log_dir
    return logger


def log_metrics(logger: logging.Logger, event: str, **metrics):
    """Log structured metrics."""
    record = logger.makeRecord(
        logger.name, logging.INFO, '', 0,
        f'{event}: {json.dumps(metrics)}',
        args=(), exc_info=None
    )
    record.metrics = metrics
    logger.handle(record)
