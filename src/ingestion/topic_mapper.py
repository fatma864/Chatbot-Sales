
"""
Map taxonomy topics onto raw RAG chunks.

Input:
    Data/processed/chunks_raw.json

Output:
    Data/processed/chunks_topic_mapped.json

Responsibilities:
    - Use taxonomy.py as the source of truth.
    - Recompute topics from scratch on every run.
    - Preserve all non-topic chunk fields.
    - Never overwrite the input file.
    - Score section, subsection, subsubsection and content.
    - Prefer heading evidence over isolated content mentions.
    - Keep weak fallback candidates for diagnostics only.
    - Provide audit, explanation and debugging utilities.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__:
    from .chunk_validation import (
        build_chunk_validation_report,
        write_validation_report,
    )
    from .taxonomy import (
        TOPICS,
        VALID_TOPICS,
        normalize,
        strip_section_prefix,
        topic_span_counts,
    )
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    from src.ingestion.chunk_validation import (
        build_chunk_validation_report,
        write_validation_report,
    )
    from src.ingestion.taxonomy import (
        TOPICS,
        VALID_TOPICS,
        normalize,
        strip_section_prefix,
        topic_span_counts,
    )


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DEFAULT_INPUT = (
    BASE_DIR / "Data" / "processed" / "chunks_raw.json"
)

DEFAULT_OUTPUT = (
    BASE_DIR / "Data" / "processed" / "chunks_topic_mapped.json"
)

DEFAULT_REPORT = (
    BASE_DIR / "Data" / "processed" / "chunk_validation_report.json"
)


# ============================================================
# SCORING CONFIGURATION
# ============================================================

# Strong evidence from headings.
SUBSECTION_WEIGHT = 8
SUBSUBSECTION_WEIGHT = 6

# Section evidence.
SECTION_AS_TITLE_WEIGHT = 10
SECTION_WEIGHT = 3
SECTION_INHERITED_WEIGHT = 3

# Content evidence is deliberately weaker.
CONTENT_HIT_WEIGHT = 1
CONTENT_CAP = 2

# Topic acceptance rules.
MIN_SCORE = 2
MAX_TOPICS = 12

# Diagnostic fallback candidates are never automatically assigned.
FALLBACK_MAX_TOPICS = 3

SPECIALIST_CONTENT_TOPICS = {
    "websites",
    "custom_software",
    "mobile_apps",
}

_TOPIC_ORDER = {
    topic: index
    for index, topic in enumerate(TOPICS)
}


# ============================================================
# TEXT HELPERS
# ============================================================

def _text(value: Any) -> str:
    """Convert optional values safely into strings."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def _topic_counts(value: Any) -> Dict[str, int]:
    """Count recognized topic mentions after normalization."""
    return topic_span_counts(normalize(_text(value)))


def _valid_counts(value: Any) -> Dict[str, int]:
    """Keep only topics declared in taxonomy.py."""
    return {
        topic: count
        for topic, count in _topic_counts(value).items()
        if topic in VALID_TOPICS
    }


def _chunk_identifier(
    chunk: Dict[str, Any],
) -> Optional[str]:
    """Return an existing identifier without inventing one."""
    value = chunk.get("chunk_uid")

    if value is None:
        value = chunk.get("chunk_id")

    return str(value) if value is not None else None


# ============================================================
# SCORING
# ============================================================

def score_topics(
    chunk: Dict[str, Any],
) -> Dict[str, int]:
    """
    Score topics using headings and content.

    Headings have stronger weights than content mentions.
    Repeated content mentions are capped to reduce noisy mappings.
    """

    section = _text(chunk.get("section"))
    subsection = _text(chunk.get("subsection"))
    subsubsection = _text(chunk.get("subsubsection"))
    content = _text(chunk.get("content"))

    section_title = strip_section_prefix(section)

    section_counts = _valid_counts(section_title)
    subsection_counts = _valid_counts(subsection)
    subsubsection_counts = _valid_counts(subsubsection)
    content_counts = _valid_counts(content)

    # Choose the section weight based on heading availability.
    if not subsection.strip():
        section_weight = SECTION_AS_TITLE_WEIGHT
    elif subsection_counts:
        section_weight = SECTION_INHERITED_WEIGHT
    else:
        section_weight = SECTION_WEIGHT

    candidates = (
        set(section_counts)
        | set(subsection_counts)
        | set(subsubsection_counts)
        | set(content_counts)
    )

    scores: Dict[str, int] = {}

    for topic in candidates:
        if topic not in VALID_TOPICS:
            continue

        score = 0

        # Subsection title evidence.
        if topic in subsection_counts:
            score += SUBSECTION_WEIGHT

        # Sub-subsection title evidence.
        if topic in subsubsection_counts:
            score += SUBSUBSECTION_WEIGHT

        # Parent section title evidence.
        if topic in section_counts:
            score += section_weight

        # Content evidence: capped and weaker than headings.
        content_hits = content_counts.get(topic, 0)

        score += min(
            content_hits * CONTENT_HIT_WEIGHT,
            CONTENT_CAP,
        )

        scores[topic] = score

    return scores


def _ranked(scores: Dict[str, int]) -> List[str]:
    """Rank by score descending, then taxonomy order."""
    return sorted(
        scores,
        key=lambda topic: (
            -scores[topic],
            _TOPIC_ORDER[topic],
        ),
    )


# ============================================================
# TOPIC ACCEPTANCE
# ============================================================

def _passing_topics(
    chunk: Dict[str, Any],
    scores: Dict[str, int],
) -> Dict[str, int]:
    """
    Return topics passing the threshold or specialist exception.

    Normal topics must reach MIN_SCORE.

    Specialist topics can pass when explicitly mentioned in content.
    """

    content_counts = _valid_counts(chunk.get("content"))
    passing: Dict[str, int] = {}

    for topic, score in scores.items():
        if score >= MIN_SCORE:
            passing[topic] = score

        elif (
            topic in SPECIALIST_CONTENT_TOPICS
            and content_counts.get(topic, 0) > 0
        ):
            passing[topic] = score

    return passing


# ============================================================
# DIAGNOSTIC FALLBACK
# ============================================================

def _fallback_topics(
    chunk: Dict[str, Any],
    scores: Dict[str, int],
) -> List[str]:
    """
    Return strongest candidates for diagnostics only.

    These candidates are NOT automatically assigned to the chunk.
    """

    if not scores:
        return []

    ranked = _ranked(scores)

    has_text = any(
        _text(chunk.get(field)).strip()
        for field in (
            "section",
            "subsection",
            "subsubsection",
            "content",
        )
    )

    if not has_text:
        return []

    best_score = scores[ranked[0]]

    if best_score <= 0:
        return []

    return [
        topic
        for topic in ranked
        if scores[topic] == best_score
    ][:FALLBACK_MAX_TOPICS]


# ============================================================
# FINAL TOPIC MAPPING
# ============================================================

def map_topics(chunk: Dict[str, Any]) -> List[str]:
    """
    Assign only topics that pass the acceptance rules.

    If no topic passes, return an empty list.
    Weak fallback candidates remain diagnostic only.
    """

    scores = score_topics(chunk)
    passing = _passing_topics(chunk, scores)

    return _ranked(passing)[:MAX_TOPICS]


# ============================================================
# EXPLANATION / DEBUGGING
# ============================================================

def explain(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Explain scores, accepted topics and rejected candidates."""

    scores = score_topics(chunk)
    ranked = _ranked(scores)

    passing_topics = _passing_topics(chunk, scores)

    passing = [
        topic
        for topic in ranked
        if topic in passing_topics
    ]

    if passing:
        kept = passing[:MAX_TOPICS]
        dropped_by_cap = passing[MAX_TOPICS:]
        fallback_candidates = []
        fallback_used = False

    else:
        kept = []
        dropped_by_cap = []

        fallback_candidates = _fallback_topics(
            chunk,
            scores,
        )

        fallback_used = bool(fallback_candidates)

    below_threshold = [
        topic
        for topic in ranked
        if topic not in passing_topics
    ]

    return {
        "chunk_uid": _chunk_identifier(chunk),
        "scores": {
            topic: scores[topic]
            for topic in ranked
        },
        "kept": kept,
        "dropped_by_cap": dropped_by_cap,
        "below_threshold": below_threshold,
        "fallback_candidates": fallback_candidates,
        "fallback_used": fallback_used,
        "config": {
            "min_score": MIN_SCORE,
            "max_topics": MAX_TOPICS,
            "subsection_weight": SUBSECTION_WEIGHT,
            "subsubsection_weight": SUBSUBSECTION_WEIGHT,
            "section_as_title_weight": SECTION_AS_TITLE_WEIGHT,
            "section_weight": SECTION_WEIGHT,
            "inherited_section_weight": SECTION_INHERITED_WEIGHT,
            "content_hit_weight": CONTENT_HIT_WEIGHT,
            "content_cap": CONTENT_CAP,
            "fallback_max_topics": FALLBACK_MAX_TOPICS,
            "specialist_content_topics": sorted(
                SPECIALIST_CONTENT_TOPICS
            ),
        },
    }


# ============================================================
# BATCH MAPPING
# ============================================================

def update_chunk_topics(
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Recompute topics and preserve every other chunk field."""

    updated: List[Dict[str, Any]] = []

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(
                f"Chunk at index {index} must be a JSON object."
            )

        # Remove stale topic metadata and recompute from scratch.
        item = {
            key: value
            for key, value in chunk.items()
            if key not in {"topic", "topics"}
        }

        item["topics"] = map_topics(chunk)
        updated.append(item)

    return updated


# ============================================================
# AUDIT
# ============================================================

def audit(chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize topic coverage and detect mapping issues."""

    distribution: Counter = Counter()
    per_chunk: Counter = Counter()

    without_topics: List[Dict[str, Any]] = []
    capped_chunks: List[Optional[str]] = []
    fallback_chunks: List[Optional[str]] = []

    for chunk in chunks:
        topics = chunk.get("topics", [])

        if not isinstance(topics, list):
            raise ValueError(
                f"Chunk {_chunk_identifier(chunk)!r} has invalid topics."
            )

        invalid_topics = set(topics) - VALID_TOPICS

        if invalid_topics:
            raise ValueError(
                f"Chunk {_chunk_identifier(chunk)!r} has unknown topics: "
                f"{sorted(invalid_topics)}"
            )

        if len(topics) > MAX_TOPICS:
            raise ValueError(
                f"Chunk {_chunk_identifier(chunk)!r} has "
                f"{len(topics)} topics; maximum is {MAX_TOPICS}."
            )

        distribution.update(topics)
        per_chunk[len(topics)] += 1

        if not topics:
            without_topics.append(chunk)

        explanation = explain(chunk)

        if explanation["dropped_by_cap"]:
            capped_chunks.append(_chunk_identifier(chunk))

        if explanation["fallback_used"]:
            fallback_chunks.append(_chunk_identifier(chunk))

    unused_topics = sorted(
        VALID_TOPICS - set(distribution),
        key=lambda topic: _TOPIC_ORDER[topic],
    )

    return {
        "total": len(chunks),
        "with_topics": len(chunks) - len(without_topics),
        "without_topics": len(without_topics),
        "without_topics_by_type": dict(
            Counter(
                chunk.get("knowledge_type", "")
                for chunk in without_topics
            )
        ),
        "without_topics_uids": [
            _chunk_identifier(chunk)
            for chunk in without_topics
        ],
        "topics_per_chunk": dict(sorted(per_chunk.items())),
        "distribution": dict(distribution.most_common()),
        "unused_topics": unused_topics,
        "capped_chunks": capped_chunks,
        "fallback_chunks": fallback_chunks,
    }


def print_audit(stats: Dict[str, Any]) -> None:
    """Print a readable topic coverage report."""

    line = "=" * 80

    print(f"\n{line}\nTOPIC AUDIT\n{line}")
    print(f"Total chunks         : {stats['total']}")
    print(f"With topics          : {stats['with_topics']}")
    print(
        f"Without topics       : {stats['without_topics']} "
        f"{stats['without_topics_by_type']}"
    )
    print(f"Topics per chunk     : {stats['topics_per_chunk']}")
    print(
        f"Capped (> {MAX_TOPICS} topics): "
        f"{len(stats['capped_chunks'])}"
    )
    print(
        f"Fallback candidates  : "
        f"{len(stats['fallback_chunks'])}"
    )
    print(f"Unused topics        : {stats['unused_topics']}")

    print("\nDistribution:")

    for topic, count in stats["distribution"].items():
        print(f"  {topic:<20}: {count}")


# ============================================================
# INSPECTION
# ============================================================

def describe_chunk(
    chunk: Dict[str, Any],
    tail: int = 180,
) -> str:
    """Format a chunk for manual inspection."""

    source = _text(chunk.get("source"))
    section = strip_section_prefix(
        _text(chunk.get("section"))
    )

    where = f"{source} | {section}"

    subsection = _text(chunk.get("subsection"))
    subsubsection = _text(chunk.get("subsubsection"))

    if subsection:
        where += f" > {subsection}"

    if subsubsection:
        where += f" > {subsubsection}"

    content = (
        _text(chunk.get("content"))
        .strip()
        .replace("\n", " ⏎ ")
    )

    identifier = _chunk_identifier(chunk) or "NO_ID"

    return (
        f"[{identifier}] {where}\n"
        f"      topics={chunk.get('topics', [])}\n"
        f"      {content[:tail]}"
    )


def chunks_with_topic(
    chunks: List[Dict[str, Any]],
    topic: str,
) -> List[Dict[str, Any]]:
    """Find chunks assigned a topic using the current scoring rules."""

    if topic not in VALID_TOPICS:
        raise ValueError(f"Unknown topic: {topic}")

    return [
        chunk
        for chunk in update_chunk_topics(chunks)
        if topic in chunk["topics"]
    ]


def problem_chunks(
    mapped: List[Dict[str, Any]],
    limit: int = 10,
    rare_threshold: int = 3,
) -> Dict[str, Any]:
    """Find chunks that may deserve manual review."""

    counts: Counter = Counter(
        topic
        for chunk in mapped
        for topic in chunk.get("topics", [])
    )

    rare_topics = {
        topic: [
            describe_chunk(chunk)
            for chunk in mapped
            if topic in chunk.get("topics", [])
        ][:limit]
        for topic, count in counts.items()
        if count <= rare_threshold
    }

    return {
        "without_topics": [
            describe_chunk(chunk)
            for chunk in mapped
            if not chunk.get("topics")
        ][:limit],

        "capped": [
            describe_chunk(chunk)
            for chunk in mapped
            if explain(chunk)["dropped_by_cap"]
        ][:limit],

        "fallback": [
            describe_chunk(chunk)
            for chunk in mapped
            if explain(chunk)["fallback_used"]
        ][:limit],

        "rare_topics": rare_topics,
    }


# ============================================================
# JSON IO
# ============================================================

def _load_chunks(input_path: Path) -> List[Dict[str, Any]]:
    """Load and validate a JSON list of chunk objects."""

    with input_path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list):
        raise ValueError(
            f"Expected a JSON list of chunks: {input_path}"
        )

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(
                f"Chunk at index {index} must be a JSON object."
            )

    return chunks


def process_file(
    input_path: Path,
    output_path: Path,
) -> Dict[str, Any]:
    """Map chunks and write to a separate output file."""

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    if input_path == output_path:
        raise ValueError(
            "Output must be a different file from input."
        )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    chunks = _load_chunks(input_path)
    updated = update_chunk_topics(chunks)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                updated,
                file,
                ensure_ascii=False,
                indent=2,
            )
            file.write("\n")

        temporary_path.replace(output_path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return audit(updated)


# ============================================================
# CLI
# ============================================================

def main(argv: Optional[List[str]] = None) -> None:
    """Run mapping, topic inspection or score explanation."""

    parser = argparse.ArgumentParser(
        description="Assign taxonomy topics to RAG chunks."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input raw chunks JSON path.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Input and output must be different files.",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional output path for the validation report.",
    )

    parser.add_argument(
        "--explain",
        metavar="CHUNK_UID",
        help="Explain topic scores for a specific chunk.",
    )

    parser.add_argument(
        "--topic",
        choices=sorted(VALID_TOPICS),
        help="Show chunks assigned a particular topic.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Show chunks with mapping issues.",
    )

    args = parser.parse_args(argv)

    if not args.input.is_file():
        raise SystemExit(
            f"Input file not found: {args.input}"
        )

    # Inspect chunks assigned to a particular topic.
    if args.topic:
        raw = _load_chunks(args.input)
        matches = chunks_with_topic(raw, args.topic)

        print(
            f"\n{len(matches)} chunks tagged '{args.topic}':\n"
        )

        print(
            "\n\n".join(
                describe_chunk(chunk)
                for chunk in matches
            ) or "(none)"
        )
        return

    # Explain one chunk without running the full pipeline.
    if args.explain:
        chunks = _load_chunks(args.input)

        matches = [
            chunk
            for chunk in chunks
            if _chunk_identifier(chunk) == args.explain
        ]

        if not matches:
            raise SystemExit(
                f"Chunk ID not found: {args.explain}"
            )

        print(
            json.dumps(
                explain(matches[0]),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    # Run mapping.
    stats = process_file(
        args.input,
        args.output,
    )

    print_audit(stats)
    print(f"\nWritten to: {args.output.resolve()}")

    # Build the validation report.
    raw_chunks = _load_chunks(args.input)
    mapped_chunks = _load_chunks(args.output)

    report_path = args.report or (
        args.output.parent / DEFAULT_REPORT.name
    )

    report = build_chunk_validation_report(
        raw_chunks,
        final_chunks=mapped_chunks,
        raw_documents_dir=BASE_DIR / "Data" / "raw",
    )

    write_validation_report(
        report,
        report_path,
    )

    print(
        f"Validation report: {report_path.resolve()}"
    )

    # Display chunks that may need manual investigation.
    if args.show:
        details = problem_chunks(mapped_chunks)

        for name in (
            "without_topics",
            "capped",
            "fallback",
        ):
            entries = details[name]

            print(
                f"\n{'-' * 80}\n"
                f"{name.upper()} ({len(entries)} shown)\n"
                f"{'-' * 80}"
            )

            print(
                "\n\n".join(entries) or "(none)"
            )

        print(
            f"\n{'-' * 80}\n"
            "RARE TOPICS (<= 3 chunks)\n"
            f"{'-' * 80}"
        )

        for topic, entries in details["rare_topics"].items():
            print(f"\n## {topic} ({len(entries)})")
            print("\n\n".join(entries) or "(none)")


if __name__ == "__main__":
    main()

