from pathlib import Path
import chromadb
import ollama

EMBED_MODEL = "qwen3-embedding:0.6b"
CHAT_MODEL = "qwen3.5:2b"

# 1. Split the document by "## " headings
text = Path("docs/brd.md").read_text(encoding="utf-8")
chunks = ["## " + part.strip() for part in text.split("## ") if part.strip()]

# 2. Embed and store (rebuilt on every run)
db = chromadb.PersistentClient(path="chroma_db")
if any(c.name == "brd" for c in db.list_collections()):
    db.delete_collection("brd")
collection = db.create_collection("brd", metadata={"hnsw:space": "cosine"})
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=ollama.embed(model=EMBED_MODEL, input=chunks).embeddings,
)

# 3. Ask questions
while question := input("\nQuestion (Enter to quit): ").strip():
    query = f"Instruct: Find the document section that answers the question\nQuery: {question}"
    vector = ollama.embed(model=EMBED_MODEL, input=query).embeddings
    result = collection.query(query_embeddings=vector, n_results=2)
    for doc, distance in zip(result["documents"][0], result["distances"][0]):
            context = "\n\n".join(result["documents"][0])
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": (
                "Answer only from the context. Name the section heading you used. "
                "If the answer is not there, say 'Not found in the document'. "
                "Reply in the language of the question."
            )},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        think=False,
    )
    print(f"\n{response.message.content}")