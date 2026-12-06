"""Central logging configuration."""
import logging
from pathlib import Path


def configure_logging() -> None:
    """Configure consistent console and rotating project-file logging."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                log_dir / "application.log",
                encoding="utf-8",
            ),
        ],
        force=True,
    )
