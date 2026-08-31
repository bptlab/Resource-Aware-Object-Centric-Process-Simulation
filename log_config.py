import copy
import datetime
import json
import logging
import pathlib
import typing as t


def log_config() -> dict[str, t.Any]:
    logs_dir = pathlib.Path(__file__).parent.parent / "logs"
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    config = copy.deepcopy(LOG_CONFIGURATION)
    config["handlers"]["rotating_file"]["filename"] = str(
        logs_dir / f"{timestamp}.log"
    )
    return config


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record: dict[str, t.Any] = {
            "timestamp": datetime.datetime.now(tz=datetime.UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "line": record.lineno,
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)


class Pm4pyFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "pm4py" not in record.pathname


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        level = record.levelname.ljust(8)
        message = f"{timestamp} [{level}] {record.name}: {record.getMessage()}"
        if record.exc_info:
            message += "\n" + self.formatException(record.exc_info)
        return message


LOG_CONFIGURATION: dict[str, t.Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "json": {"()": JsonFormatter},
        "text": {"()": TextFormatter},
    },
    "filters": {
        "pm4py": {"()": Pm4pyFilter},
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "text",
            "stream": "ext://sys.stdout",
            "filters": ["pm4py"],
        },
        "rotating_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "INFO",
            "formatter": "json",
            "filename": "logs/app.log",
            "maxBytes": 10485760,
            "backupCount": 5,
            "filters": ["pm4py"],
        },
    },
    "root": {"handlers": ["console", "rotating_file"], "level": "DEBUG"},
}
