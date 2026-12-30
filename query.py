"""Query the 10-K corpus: retrieve relevant chunks -> LLM answers with citations."""
from pathlib import Path

import chromadb
import ollama

CHROMA_DIR = Path("data/chroma")
COLLECTION = "sec_filings"
TOP_K = 5
EMBED_MODEL = "nomic-embed-text"
ANSWER_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """You are a careful legal-financial document analyst. Answer the user's question using ONLY the context below.

Rules:
1. Base every claim on the context. If the context does not contain the answer, say exactly: "The provided documents do not contain enough information to answer this."
2. After each claim, cite like this: [source: DOC_ID chunk N]
3. If the context only partially answers, say explicitly what is missing.
4. Be concise. Quote exact figures when present.
5. Use the exact terminology and figures from the context (e.g. if the document says "net sales", do not paraphrase it as "revenue").

Context:
{context}
"""


def retrieve(question: str, k: int = TOP_K):
    """Embed the question, search ChromaDB, return top-k chunks with metadata."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    col = client.get_collection(COLLECTION)
    q_emb = ollama.embed(model=EMBED_MODEL, input=question).embeddings[0]
    res = col.query(
        query_embeddings=[q_emb], n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def answer(question: str, history: list | None = None):
    retrieved = retrieve(question)
    context = "\n\n---\n\n".join(
        f"[source: {m['source']} chunk {m['chunk_index']} | relevance {d:.3f}]\n{doc}"
        for doc, m, d in retrieved
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})
    r = ollama.chat(
        model=ANSWER_MODEL,
        messages=messages,
        options={"temperature": 0.2},
    )
    return r.message.content, retrieved


def main():
    print("Legal/Finance Document Intelligence — type 'quit' to exit\n")
    print("(First question is slow - model loads into RAM. ~30-60s. Then it's faster.)")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        text, retrieved = answer(q)
        print(f"\nANSWER:\n{text}")
        print("\nRETRIEVED (lower relevance score = better match):")
        for doc, m, d in retrieved:
            print(f"  {d:.3f}  {m['source']} chunk {m['chunk_index']}")


if __name__ == "__main__":
    main()