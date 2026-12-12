
"""Load and clean raw Markdown documents.

Responsibilities:
- Validate the documents directory and file paths.
- Read Markdown using UTF-8.
- Clean document text.
- Return each document with its source path.

This module does not classify metadata, call an LLM, or split chunks.
"""

from pathlib import Path

from ..config import DOCUMENTS_DIR
from .cleaner import clean_text


def load_markdown_file(file_path: str | Path) -> str:
    """Read one Markdown file and return its cleaned content."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, got: {path}")

    if path.suffix.lower() != ".md":
        raise ValueError(f"Expected a Markdown file, got: {path.suffix}")

    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Could not decode Markdown file as UTF-8: {path}"
        ) from exc

    return clean_text(content)


def load_markdown_files(
    documents_dir: str | Path = DOCUMENTS_DIR,
) -> list[tuple[Path, str]]:
    """Load all Markdown files recursively.

    Returns:
        A list of (absolute_file_path, cleaned_content) tuples.
    """

    directory = Path(documents_dir).resolve()

    if not directory.exists():
        raise FileNotFoundError(
            f"Documents directory not found: {directory}"
        )

    if not directory.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, got: {directory}"
        )

    markdown_files = sorted(
        (
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() == ".md"
        ),
        key=lambda path: path.as_posix().lower(),
    )

    return [
        (file_path.resolve(), load_markdown_file(file_path))
        for file_path in markdown_files
    ]

