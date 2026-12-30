"""Milestone 0: verifying the full stack end-to-end."""
import ollama

# 1. List local models
models = [m.model for m in ollama.list().models]
print("Installed models:", models)

def has_model(name: str) -> bool:
    """Match 'name' or 'name:latest'."""
    return any(m == name or m == name + ":latest" for m in models)

assert has_model("qwen2.5:3b"), "qwen2.5:3b not found - run: ollama pull qwen2.5:3b"
assert has_model("nomic-embed-text"), "nomic-embed-text not found - run: ollama pull nomic-embed-text"
# 2. Chat completion
r = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "Reply with exactly: STACK OK"}],
)
print("Chat test:", r.message.content)

# 3. Embedding (this is how we turn documents into searchable vectors)
e = ollama.embed(model="nomic-embed-text", input="What is a promissory note?")
print("Embedding dimensions:", len(e.embeddings[0]))

print("\nALL CHECKS PASSED - ready to build the RAG system.")