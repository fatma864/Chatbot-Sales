
import json
from pathlib import Path

path = Path("Data/processed/chunks_raw.json")

if not path.exists():
    print("ERROR: chunks_raw.json was not found.")
else:
    chunks = json.loads(path.read_text(encoding="utf-8"))

    faq_chunks = [
        (i, chunk)
        for i, chunk in enumerate(chunks)
        if chunk.get("knowledge_type") == "faq"
    ]

    print("Total chunks:", len(chunks))
    print("FAQ chunks:", len(faq_chunks))
    print("=" * 80)

    for i, chunk in faq_chunks[:8]:
        content = chunk.get("content", "")

        print("Index:", i)
        print("UID:", chunk.get("chunk_uid"))
        print("Length:", len(content))
        print("Section:", chunk.get("section"))
        print("Subsection:", chunk.get("subsection"))
        print("Content:")
        print(content[:1200])
        print("=" * 80)
