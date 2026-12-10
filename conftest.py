"""Pytest root marker.

Its presence at the repo root makes pytest treat this directory as the rootdir and put it
on `sys.path`, so `import feddiff` resolves however pytest is invoked.

Without it, bare `pytest tests/` adds only `tests/` to the path and every test file fails at
collection with `ModuleNotFoundError: No module named 'feddiff'`. `python -m pytest` happens
to work because `python -m` prepends the working directory — which is why this went
unnoticed locally and only surfaced when scripts/setup_server.sh ran plain `pytest`.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
