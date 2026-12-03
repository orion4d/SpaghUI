"""Share the server's execution log with its terminal and Studio Console."""

import logging
import sys
from collections import deque


log = logging.getLogger("orion4d")


class ConsoleHistory(logging.Handler):
    def __init__(self):
        super().__init__()
        self.entries = deque(maxlen=500)
        self.cursor = 0

    def emit(self, record):
        self.cursor += 1
        self.entries.append({"id": self.cursor, "level": record.levelname, "text": self.format(record)})

    def since(self, after):
        with self.lock:
            reset = after > self.cursor
            return {"cursor": self.cursor, "entries": [entry for entry in self.entries if reset or entry["id"] > after],
                    "reset": reset}


history = ConsoleHistory()
history.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
log.addHandler(history)
log.setLevel(logging.INFO)
log.propagate = False


def enable_terminal():
    output = logging.StreamHandler(sys.stdout)
    output.setFormatter(history.formatter)
    log.addHandler(output)
