"""Make the ``logsig_rnn`` package importable when it has not been pip-installed.

Every script starts with ``import _bootstrap``; it also switches the working directory to
the repository root so that the relative paths of the configs (``data/``, ``outputs/``)
resolve identically from anywhere.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
os.chdir(ROOT)
