"""Command-line entry point for generating raw RAG chunks."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__:
    from .chunker import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.ingestion.chunker import main


if __name__ == "__main__":
    main()
