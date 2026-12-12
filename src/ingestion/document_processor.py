
"""Process raw Markdown files into metadata-enriched documents."""

import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import DOCUMENTS_DIR

from .loaders import load_markdown_files
from .metadata_enricher import MetadataEnricher


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "documents_enriched.json"


def create_document_id(source: str | Path) -> str:
    """Generate a stable ID from a document's relative path."""

    normalized_source = Path(source).as_posix().lower()
    digest = hashlib.sha256(
        normalized_source.encode("utf-8")
    ).hexdigest()[:16]

    return f"doc_{digest}"


class DocumentProcessor:
    """Load Markdown files, enrich metadata, and save the results."""

    def __init__(self) -> None:
        self.metadata_enricher = MetadataEnricher()

    def process_document(
        self,
        source: str | Path,
        content: str,
    ) -> dict[str, Any]:
        """Create one metadata-enriched document."""

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Document content must not be empty.")

        source_path = Path(source).resolve()

        try:
            relative_source = source_path.relative_to(PROJECT_ROOT)
        except ValueError as exc:
            raise ValueError(
                f"Source file is outside the project directory: {source_path}"
            ) from exc

        source_string = relative_source.as_posix()
        metadata = self.metadata_enricher.enrich(content)

        return {
            "document_id": create_document_id(source_string),
            "source": source_string,
            "content": content,
            **metadata,
        }

    def process_all(
        self,
        documents_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Process every Markdown file in the selected directory."""

        if documents_dir is None:
            loaded_documents = load_markdown_files()
        else:
            loaded_documents = load_markdown_files(documents_dir)

        return [
            self.process_document(source, content)
            for source, content in loaded_documents
        ]

    def save_documents(
        self,
        documents: list[dict[str, Any]],
        output_path: str | Path = OUTPUT_PATH,
    ) -> Path:
        """Save processed documents as UTF-8 JSON."""

        destination = Path(output_path).resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = destination.with_suffix(
            destination.suffix + ".tmp"
        )

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    documents,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )
                file.write("\n")

            temporary_path.replace(destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return destination

    def run(
        self,
        documents_dir: str | Path | None = None,
        output_path: str | Path = OUTPUT_PATH,
    ) -> Path:
        """Process all documents and save them."""

        documents = self.process_all(documents_dir)
        return self.save_documents(documents, output_path)

