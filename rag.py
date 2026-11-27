import os
import ollama
import chromadb

DOCS_FOLDER = "docs"
EMBED_MODEL = "nomic-embed-text"

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection(
    name="it_docs", metadata={"hnsw:space": "cosine"}
)


def embed(text: str) -> list[float]:
    """Text -> vector (list of numbers)"""
    return ollama.embed(model=EMBED_MODEL, input=text)["embeddings"][0]


def load_chunks() -> list[dict]:
    """Read every .md file and split it into chunks by '##' sections."""
    chunks = []
    for filename in os.listdir(DOCS_FOLDER):
        if not filename.endswith(".md"):
            continue
        with open(os.path.join(DOCS_FOLDER, filename), encoding="utf-8") as f:
            text = f.read()

        title = text.split("\n")[0]           # "# Wi-Fi Troubleshooting Guide"
        sections = text.split("\n## ")[1:]    # skip the title part
        for i, section in enumerate(sections):
            chunks.append({
                "id": f"{filename}-{i}",
                "text": f"{title}\n## {section}".strip(),
                "source": filename,
            })
    return chunks


def build_index() -> None:
    """Embed all chunks and store them in ChromaDB."""
    old_ids = collection.get()["ids"]
    if old_ids:
        collection.delete(ids=old_ids)        # fresh start every time

    chunks = load_chunks()
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=[embed(c["text"]) for c in chunks],
        metadatas=[{"source": c["source"]} for c in chunks],
    )
    print(f"Indexed {len(chunks)} chunks")


def retrieve(query: str, k: int = 2) -> list[dict]:
    """Find the k most similar chunks for a query."""
    result = collection.query(query_embeddings=[embed(query)], n_results=k)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


if __name__ == "__main__":
    build_index()
    query = "my laptop cannot connect to the network"
    for r in retrieve(query):
        print("\n---", r["source"], "| distance:", round(r["distance"], 3))
        print(r["text"])