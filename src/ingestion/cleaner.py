
"""Text cleaning utilities."""

import re


def _normalize_line(line: str) -> str:
    """Remove trailing whitespace while preserving list indentation."""
    line = line.rstrip()

    # Normalize heading indentation without changing other lines.
    if line.lstrip().startswith("#"):
        return line.lstrip()

    return line


def clean_text(text: str) -> str:
    """Clean text while preserving Markdown structure."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Normalize Windows and old-style line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Normalize individual lines while preserving nested-list indentation.
    lines = [_normalize_line(line) for line in text.split("\n")]
    text = "\n".join(lines)

    # Reduce 3+ consecutive newlines to a maximum of 2.
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Preserve horizontal rules (---, ***, ___) because they are
    # valid Markdown and may also be meaningful in document front matter.
    return text.strip()