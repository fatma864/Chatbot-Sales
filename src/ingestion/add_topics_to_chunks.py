
"""Classify every chunk and add validated topics.

Features:
- Preserves the original input file.
- Supports list-based JSON and {"chunks": [...]} formats.
- Supports JSON dictionaries representing LangChain Documents.
- Saves classification evidence in a separate audit file.
- Retries failed chunks with exponential backoff.
- Supports safe resume, limited test runs, and parallel workers.
- Saves progress atomically.
- Protects input, output, and audit files from path collisions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.ingestion.topic_classifier import classify_chunk_topics


# ============================================================
# 1. Default paths
# ============================================================

DEFAULT_INPUT = Path("Data/processed/chunks.json")
DEFAULT_OUTPUT = Path("Data/processed/chunks_topic_mapped.json")
DEFAULT_AUDIT = Path("Data/processed/chunks_topic_audit.json")


# ============================================================
# 2. JSON helpers
# ============================================================

def load_json(path: Path) -> Any:
    """Load UTF-8 JSON, including files with a BOM."""
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def save_json_atomic(path: Path, data: Any) -> None:
    """Write JSON to a temporary file, then replace the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")

    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")

        os.replace(temp_path, path)

    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def split_document(data: Any):
    """Return chunks and a function that restores the original JSON shape."""
    if isinstance(data, list):
        return data, lambda items: items

    if isinstance(data, dict) and isinstance(data.get("chunks"), list):
        return data["chunks"], lambda items: {**data, "chunks": items}

    raise ValueError(
        'Expected a JSON list or an object containing a "chunks" list.'
    )


# ============================================================
# 3. Chunk helpers
# ============================================================

def get_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Return metadata for dictionary-based chunks."""
    metadata = chunk.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def get_holder(
    chunk: dict[str, Any],
    create: bool = False,
) -> dict[str, Any]:
    """Return the dictionary where topics belong."""
    if "page_content" not in chunk:
        return chunk

    metadata = chunk.get("metadata")

    if isinstance(metadata, dict):
        return metadata

    if create:
        chunk["metadata"] = {}
        return chunk["metadata"]

    return {}


def get_content(chunk: Any) -> str:
    """Read content from a JSON dictionary."""
    if not isinstance(chunk, dict):
        return ""

    value = chunk.get("page_content")
    if not isinstance(value, str):
        value = chunk.get("content")

    return value if isinstance(value, str) else ""


def has_topics(chunk: Any) -> bool:
    """Check whether a chunk has a valid topics list."""
    if not isinstance(chunk, dict):
        return False

    topics = get_holder(chunk).get("topics")
    return (
        isinstance(topics, list)
        and all(isinstance(topic, str) for topic in topics)
    )


def chunk_label(index: int, chunk: Any) -> str:
    """Build a readable identifier for logs and audit records."""
    if isinstance(chunk, dict):
        metadata = get_metadata(chunk)

        for source in (chunk, metadata):
            for key in ("chunk_uid", "chunk_id", "id"):
                value = source.get(key)
                if isinstance(value, (str, int)) and str(value):
                    return f"#{index} ({value})"

    return f"#{index}"


def chunk_signature(chunk: Any) -> tuple:
    """Build a signature for safe resume matching."""
    if not isinstance(chunk, dict):
        return ("invalid", repr(chunk))

    metadata = get_metadata(chunk)
    content = get_content(chunk)

    # Prefer stable IDs when available, but also verify content.
    stable_id = None
    for source in (chunk, metadata):
        for key in ("chunk_uid", "chunk_id", "id"):
            value = source.get(key)
            if isinstance(value, (str, int)) and str(value):
                stable_id = (key, str(value))
                break
        if stable_id:
            break

    return (
        stable_id,
        content,
        metadata.get("source"),
        metadata.get("section_path"),
    )


# ============================================================
# 4. Classification and retries
# ============================================================

def classify_with_retry(
    chunk: dict[str, Any],
    retries: int,
) -> dict[str, Any]:
    """Retry classification failures with exponential backoff."""
    last_error = None

    for attempt in range(retries + 1):
        try:
            return classify_chunk_topics(chunk)

        except Exception as error:
            last_error = error

            if attempt < retries:
                wait_seconds = 2 ** attempt
                print(
                    f"Retry {attempt + 1}/{retries} after "
                    f"{wait_seconds}s: {type(error).__name__}: {error}",
                    flush=True,
                )
                time.sleep(wait_seconds)

    raise RuntimeError(
        f"Classification failed after {retries + 1} attempts: {last_error}"
    ) from last_error


# ============================================================
# 5. CLI arguments
# ============================================================

def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Classify topics for chunks in a JSON file."
    )

    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)

    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="Disable audit output.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching, previously classified chunks.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Concurrent LLM requests. Start with 1 or 2.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Additional attempts after failures.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=5,
        help="Save progress after this many completed chunks.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Classify at most N pending chunks.",
    )

    return parser.parse_args(argv)


# ============================================================
# 6. Main pipeline
# ============================================================

def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args(argv)

    if args.workers < 1:
        print("--workers must be at least 1.", file=sys.stderr)
        return 2

    if args.retries < 0:
        print("--retries cannot be negative.", file=sys.stderr)
        return 2

    if args.save_every < 1:
        print("--save-every must be at least 1.", file=sys.stderr)
        return 2

    if args.limit is not None and args.limit < 0:
        print("--limit cannot be negative.", file=sys.stderr)
        return 2

    # --------------------------------------------------------
    # Protect files from accidental overwrites.
    # --------------------------------------------------------

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    audit_path = args.audit.resolve()

    if input_path == output_path:
        print(
            "Error: Input and output files must be different.",
            file=sys.stderr,
        )
        return 2

    if not args.no_audit and (
        audit_path == input_path or audit_path == output_path
    ):
        print(
            "Error: Audit file must be different from input and output.",
            file=sys.stderr,
        )
        return 2

    if not input_path.is_file():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2

    try:
        original_data = load_json(input_path)
        original_chunks, rebuild = split_document(original_data)

    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"Could not load input: {error}", file=sys.stderr)
        return 2

    chunks = list(original_chunks)
    audit: dict[str, Any] = {}
    failed: dict[int, str] = {}
    already_done: set[int] = set()

    # --------------------------------------------------------
    # Resume previously classified chunks.
    # --------------------------------------------------------

    if args.resume and output_path.is_file():
        try:
            previous_data = load_json(output_path)
            previous_chunks, _ = split_document(previous_data)

            if len(previous_chunks) != len(chunks):
                print(
                    "Existing output has a different chunk count. "
                    "Resume skipped.",
                    file=sys.stderr,
                )
            else:
                for index, previous_chunk in enumerate(previous_chunks):
                    current_chunk = chunks[index]

                    if (
                        isinstance(previous_chunk, dict)
                        and isinstance(current_chunk, dict)
                        and has_topics(previous_chunk)
                        and chunk_signature(previous_chunk)
                        == chunk_signature(current_chunk)
                    ):
                        # Copy only the topics into the current chunk.
                        previous_topics = get_holder(previous_chunk).get(
                            "topics"
                        )
                        get_holder(current_chunk, create=True)[
                            "topics"
                        ] = list(previous_topics)

                        already_done.add(index)

                if not args.no_audit and audit_path.is_file():
                    previous_audit = load_json(audit_path)

                    if isinstance(previous_audit, dict):
                        records = previous_audit.get("chunks", {})

                        if isinstance(records, dict):
                            audit = {
                                key: value
                                for key, value in records.items()
                                if key.isdigit()
                                and int(key) in already_done
                            }

                print(
                    f"Resuming: {len(already_done)} matching chunks "
                    "already classified."
                )

        except (OSError, json.JSONDecodeError, ValueError) as error:
            print(
                f"Could not resume previous output: {error}. "
                "Resume skipped.",
                file=sys.stderr,
            )

    # --------------------------------------------------------
    # Validate chunks and prepare pending work.
    # --------------------------------------------------------

    pending: list[int] = []

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            failed[index] = "Chunk is not a JSON object."
        elif not get_content(chunk).strip():
            failed[index] = "Chunk content is empty or missing."
        elif index not in already_done:
            pending.append(index)

    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"Input: {input_path}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Already classified: {len(already_done)}")
    print(f"Pending this run: {len(pending)}")
    print(f"Workers: {args.workers}")
    print()

    def save_progress() -> None:
        save_json_atomic(output_path, rebuild(chunks))

        if not args.no_audit:
            save_json_atomic(
                audit_path,
                {
                    "input": str(input_path),
                    "output": str(output_path),
                    "chunks": audit,
                    "failed": {
                        str(index): message
                        for index, message in sorted(failed.items())
                    },
                },
            )

    try:
        save_progress()
    except OSError as error:
        print(f"Could not save initial output: {error}", file=sys.stderr)
        return 2

    # --------------------------------------------------------
    # Run classification.
    # --------------------------------------------------------

    finished = 0
    interrupted = False
    pool = ThreadPoolExecutor(max_workers=args.workers)

    try:
        futures = {
            pool.submit(
                classify_with_retry,
                chunks[index],
                args.retries,
            ): index
            for index in pending
        }

        for future in as_completed(futures):
            index = futures[future]
            label = chunk_label(index, chunks[index])
            finished += 1

            try:
                result = future.result()
                topics = result.get("topics")

                if (
                    not isinstance(topics, list)
                    or any(not isinstance(topic, str) for topic in topics)
                ):
                    raise ValueError(
                        "Classifier returned an invalid topics list."
                    )

                holder = get_holder(chunks[index], create=True)
                holder["topics"] = topics

                audit[str(index)] = {
                    "chunk": label,
                    **result,
                }

                failed.pop(index, None)

                print(
                    f"[{finished}/{len(pending)}] {label}: "
                    f"{', '.join(topics) if topics else '(no topics)'}",
                    flush=True,
                )

            except Exception as error:
                failed[index] = f"{type(error).__name__}: {error}"

                print(
                    f"[{finished}/{len(pending)}] {label}: FAILED - "
                    f"{failed[index]}",
                    flush=True,
                )

            if finished % args.save_every == 0:
                save_progress()

    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted. Saving completed results...")

    finally:
        pool.shutdown(wait=not interrupted, cancel_futures=interrupted)
        save_progress()

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    successful_indices = already_done | {
        int(index)
        for index in audit
        if index.isdigit()
    }

    classified_count = sum(
        1
        for index in successful_indices
        if index < len(chunks) and has_topics(chunks[index])
    )

    topic_counts = Counter(
        topic
        for index in successful_indices
        if index < len(chunks) and isinstance(chunks[index], dict)
        for topic in get_holder(chunks[index]).get("topics", [])
    )

    empty_topics_count = sum(
        1
        for index in successful_indices
        if index < len(chunks)
        and isinstance(chunks[index], dict)
        and get_holder(chunks[index]).get("topics") == []
    )

    print("\n" + "=" * 55)
    print("CLASSIFICATION SUMMARY")
    print("=" * 55)
    print(f"Successfully classified: {classified_count}/{len(chunks)}")
    print(f"Successfully classified with empty topics: {empty_topics_count}")
    print(f"Failed chunks: {len(failed)}")

    print("\nTopic counts:")
    for topic, count in topic_counts.most_common():
        print(f"  {topic}: {count}")

    print(f"\nOutput file: {output_path}")

    if not args.no_audit:
        print(f"Audit file:  {audit_path}")

    if interrupted:
        return 130

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())