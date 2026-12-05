"""Deterministic PDF ingestion, chunking with stable IDs, and ChromaDB indexing."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import List

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import (
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CHUNKS_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_BASE_DIR,
    MIN_CHUNK_CHARS,
    PDF_PREFIX_MAP,
)


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    source: str
    page: int
    chunk_index: int
    text: str


def clean_page_text(text: str) -> str:
    """Normalize non-breaking spaces and excessive blank lines while preserving structure."""
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    normalized = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", normalized).strip()


def is_noise_chunk(text: str) -> bool:
    """Filter out Table of Contents dot-leader lines and title-only fragments."""
    if re.search(r"\.{5,}", text):
        return True
    words = re.findall(r"[A-Za-z]{2,}", text)
    return len(words) < 6


def _doc_prefix(pdf_name: str) -> str:
    if pdf_name in PDF_PREFIX_MAP:
        return PDF_PREFIX_MAP[pdf_name]
    stem = Path(pdf_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug[:10] or "doc"


def build_chunks(
    kb_dir: Path = KNOWLEDGE_BASE_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    min_chars: int = MIN_CHUNK_CHARS,
) -> List[ChunkRecord]:
    """Deterministically extract and chunk all PDFs in ``kb_dir`` with stable IDs."""
    pdf_files = sorted(Path(kb_dir).glob("*.pdf"), key=lambda p: p.name)
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {kb_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    records: List[ChunkRecord] = []
    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        prefix = _doc_prefix(pdf_path.name)
        for page_num, page in enumerate(reader.pages, start=1):
            cleaned = clean_page_text(page.extract_text() or "")
            if not cleaned:
                continue
            parts = splitter.split_text(cleaned)
            local_idx = 0
            for part in parts:
                text = part.strip()
                if len(text) < min_chars or is_noise_chunk(text):
                    continue
                chunk_id = f"{prefix}_p{page_num:02d}_c{local_idx:02d}"
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        source=pdf_path.name,
                        page=page_num,
                        chunk_index=local_idx,
                        text=text,
                    )
                )
                local_idx += 1

    return records


def save_chunks_jsonl(records: List[ChunkRecord], out_path: Path = CHUNKS_PATH) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")


def load_chunks_jsonl(chunks_path: Path = CHUNKS_PATH) -> List[ChunkRecord]:
    records: List[ChunkRecord] = []
    with Path(chunks_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(ChunkRecord(**obj))
    return records


def rebuild_chroma_index(
    records: List[ChunkRecord],
    chroma_dir: Path = CHROMA_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model: str = EMBEDDING_MODEL,
) -> int:
    """Idempotently rebuild the ChromaDB collection with explicit chunk IDs."""
    chroma_dir = Path(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    embedder = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = [r.chunk_id for r in records]
    documents = [r.text for r in records]
    metadatas = [
        {"chunk_id": r.chunk_id, "source": r.source, "page": r.page, "chunk_index": r.chunk_index}
        for r in records
    ]
    vectors = embedder.embed_documents(documents)

    collection.add(
        ids=ids,
        embeddings=vectors,
        documents=documents,
        metadatas=metadatas,
    )
    return collection.count()


def verify_index(
    chunks_path: Path = CHUNKS_PATH,
    chroma_dir: Path = CHROMA_DB_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Verify ``chunks.jsonl`` and ChromaDB collection exist, match, and have unique IDs."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")
    records = load_chunks_jsonl(chunks_path)
    ids = [r.chunk_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk_ids found in chunks.jsonl")

    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_collection(name=collection_name)
    count = collection.count()
    if count != len(records):
        raise ValueError(
            f"Mismatch between chunks.jsonl ({len(records)}) and ChromaDB ({count})"
        )
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest pedagogy PDFs into JSONL and ChromaDB.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify chunks.jsonl and ChromaDB match without rebuilding.",
    )
    args = parser.parse_args()

    if args.verify:
        count = verify_index()
        print(f"Verified chunks.jsonl and ChromaDB '{COLLECTION_NAME}': {count} unique chunks.")
        return

    records = build_chunks()
    save_chunks_jsonl(records, CHUNKS_PATH)
    count = rebuild_chroma_index(records)
    print(f"Ingested {len(records)} unique chunks to {CHUNKS_PATH} and {count} vectors to {CHROMA_DB_DIR}.")


if __name__ == "__main__":
    main()
