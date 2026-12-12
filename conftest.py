"""
conftest.py
===========
Root-level pytest configuration for the Select Code Sales Chatbot project.

Fixes:
1. Windows cp1252 UnicodeEncodeError when printing Arabic text during tests.
   All test print() calls use sys.stdout which defaults to cp1252 on Windows.
   Reconfiguring to utf-8 here applies project-wide before any test runs.

2. Ensures src/reterival, src/ingestion, and src/ are on sys.path so that
   all test files can import pipeline modules without manually exporting PYTHONPATH.
"""

import sys
from pathlib import Path

# Fix 1: Arabic output on Windows terminals
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Fix 2: Ensure retrieval and ingestion modules are importable
_PROJECT_ROOT = Path(__file__).resolve().parent
for _import_path in (
    str(_PROJECT_ROOT / "src"),
    str(_PROJECT_ROOT / "src" / "reterival"),
    str(_PROJECT_ROOT / "src" / "ingestion"),
):
    if _import_path not in sys.path:
        sys.path.insert(0, _import_path)
