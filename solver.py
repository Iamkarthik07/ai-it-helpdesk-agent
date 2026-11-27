from llm import ask_llm
from rag import retrieve

MAX_DISTANCE = 0.47   # above this = not relevant

NOT_FOUND = "I could not find this in the company documents. Please raise a ticket."

SYSTEM_PROMPT = f"""You are an IT helpdesk assistant for a company.
Answer ONLY using the context provided.
Do NOT add any detail, reason, or step that is not written in the context.
If the context does not contain the answer, say exactly:
"{NOT_FOUND}"
Give clear numbered steps. Keep it short."""


def generate_solution(problem: str) -> dict:
    results = retrieve(problem, k=2)
    chunks = [c for c in results if c["distance"] < MAX_DISTANCE]

    if not chunks:
        return {"answer": NOT_FOUND, "sources": [],
                "distances": [round(c["distance"], 3) for c in results]}

    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"""Context:
{context}

Employee problem: {problem}

Solution:"""

    return {
        "answer": ask_llm(prompt, system=SYSTEM_PROMPT),
        "sources": sorted({c["source"] for c in chunks}),
        "distances": [round(c["distance"], 3) for c in results],
    }


if __name__ == "__main__":
    for problem in [
        "my laptop cannot connect to the network",
        "I want Photoshop installed on my laptop",
        "my coffee machine is not working",
    ]:
        result = generate_solution(problem)
        print("\n=== PROBLEM:", problem)
        print(result["answer"])
        print("SOURCES:", result["sources"], "| DISTANCES:", result["distances"])