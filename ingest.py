"""Ingest raw 10-K filings into ChromaDB: clean -> chunk -> embed -> store."""
import re
import time
from pathlib import Path

import chromadb
import ollama
from bs4 import BeautifulSoup

RAW_DIR = Path("data/raw_docs")
CHROMA_DIR = Path("data/chroma")
COLLECTION = "sec_filings"

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # overlap so sentences at boundaries keep context
EMBED_BATCH = 32


def clean_html(html: str) -> str:
    """Strip HTML tags/scripts and drop junk lines from a 10-K filing."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text("\n")
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) >= 40:   # drop page numbers, TOC dots, boilerplate fragments
            lines.append(line)
    return "\n".join(lines)


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping chunks of ~CHUNK_SIZE characters."""
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - CHUNK_OVERLAP
    return chunks


def main():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    raw_files = sorted(RAW_DIR.glob("*_10k.htm"))
    print(f"Found {len(raw_files)} filings")

    for path in raw_files:
        doc_id = path.stem   # e.g. AAPL_10k
        # skip if already ingested (rerunnable script - a real engineering habit)
        if col.get(ids=[f"{doc_id}_0"])["ids"]:
            print(f"{doc_id}: already ingested, skipping")
            continue

        text = clean_html(path.read_text(encoding="utf-8", errors="ignore"))
        chunks = chunk_text(text)
        print(f"{doc_id}: {len(chunks)} chunks (embedding on CPU - slow, that's normal)...", flush=True)

        ids, embeddings, metadatas = [], [], []
        t0 = time.time()
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i:i + EMBED_BATCH]
            resp = ollama.embed(model="nomic-embed-text", input=batch)
            for j, emb in enumerate(resp.embeddings):
                idx = i + j
                ids.append(f"{doc_id}_{idx}")
                embeddings.append(emb)
                metadatas.append({"source": doc_id, "chunk_index": idx})
            done = min(i + EMBED_BATCH, len(chunks))
            print(f"  {done}/{len(chunks)} embedded ({time.time()-t0:.0f}s)", flush=True)

        col.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        print(f"{doc_id}: stored in ChromaDB")

    print(f"\nDONE. Total chunks in collection: {col.count()}")


if __name__ == "__main__":
    main()