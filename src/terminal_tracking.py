import sys
import os
import logging

class PrintToLogger:
    """Redirect print statements to both console and log file."""
    def __init__(self, original_stdout):
        self.original_stdout = original_stdout

    def write(self, message):
        if message.strip():  # Avoid logging blank lines
            logging.info(message.strip())
        else:
            self.original_stdout.write(message)

    def flush(self):
        self.original_stdout.flush()

    def isatty(self):
        return self.original_stdout.isatty()
