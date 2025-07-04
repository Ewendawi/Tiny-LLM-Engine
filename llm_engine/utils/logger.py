import logging
from datetime import datetime
import os
import sys


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO) 
formatter = logging.Formatter('[%(asctime)s][%(levelname)s]: %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def setup_logger_level(level: int = logging.INFO) -> None:
    logger.setLevel(level)
    console_handler.setLevel(level)

def ev_logger() -> logging.Logger:
    return logger

def switch_to_file_logging(level: int = logging.DEBUG) -> None:
    file_name = "llm_engine_" + datetime.now().strftime("_%Y%m%d_%H%M%S") + ".log"
    log_file = ".logs/" + file_name
    if not os.path.exists(".logs"):
        os.makedirs(".logs")

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    formatter = logging.Formatter('[%(asctime)s][%(levelname)s]: %(message)s')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)