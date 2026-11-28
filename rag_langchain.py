from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from rag import load_chunks                             
from solver import SYSTEM_PROMPT, NOT_FOUND, MAX_DISTANCE  

embeddings = OllamaEmbeddings(model="nomic-embed-text")
store = Chroma(
    collection_name="it_docs_lc",
    embedding_function=embeddings,
    persist_directory="chroma_db_lc",
    collection_metadata={"hnsw:space": "cosine"},
)


def build_index():
    store.reset_collection()
    docs = [Document(page_content=c["text"], metadata={"source": c["source"]})
            for c in load_chunks()]
    store.add_documents(docs)
    print(f"Indexed {len(docs)} chunks")


def retrieve(query: str, k: int = 2):
    return store.similarity_search_with_score(query, k=k)


# 2. Chain: prompt -> LLM -> text (replaces our ask_llm())
llm = ChatOllama(model="llama3.2", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nEmployee problem: {problem}\n\nSolution:"),
])
chain = prompt | llm | StrOutputParser()


def answer(problem: str) -> dict:
    results = retrieve(problem)
    chunks = [(d, s) for d, s in results if s < MAX_DISTANCE]
    if not chunks:
        return {"answer": NOT_FOUND, "sources": []}
    context = "\n\n".join(d.page_content for d, _ in chunks)
    return {
        "answer": chain.invoke({"context": context, "problem": problem}),
        "sources": sorted({d.metadata["source"] for d, _ in chunks}),
    }


if __name__ == "__main__":
    build_index()
    for q in ["my laptop cannot connect to the network",
              "pc hanging a lot since morning",
              "my coffee machine is not working"]:
        r = answer(q)
        print("\n>>", q)
        print(r["answer"])
        print("SOURCES:", r["sources"])