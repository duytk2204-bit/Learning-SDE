"""Make ``src/`` importable when the package is not pip-installed.

Works both with ``python -m unittest discover -s tests`` and with ``pytest``.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
