from typing import Literal
from pydantic import BaseModel

from llm import ask_llm_structured
from rag import retrieve


class Triage(BaseModel):
    priority: Literal["HIGH", "MEDIUM", "LOW"]
    next_action: str
    reason: str


SYSTEM_PROMPT = """You are an IT helpdesk triage assistant.
Decide the priority and the next action for the employee's problem.

Priority guide:
- HIGH: many employees affected, or the employee is blocked from working and cannot wait.
- MEDIUM: one employee has a problem that slows down work, but can still work.
- LOW: a request or a minor issue with no urgency.
If the company documents mention a priority for this situation, follow them.

next_action: one short sentence telling what should happen next.
reason: one short sentence explaining why you chose this priority.

Use only facts from the company documents. Do not invent steps or approval rules.
If no company documents are found, next_action must be exactly:
"Raise a ticket to the IT Support Team for manual review." """


def triage(problem: str) -> Triage:
    chunks = [c for c in retrieve(problem, k=2) if c["distance"] < 0.47]

    if not chunks:
        # No company documents found: no need to ask the LLM
        return Triage(
            priority="LOW",
            next_action="Raise a ticket to the IT Support Team for manual review.",
            reason="No related company documents were found.",
        )

    context = "\n\n".join(c["text"] for c in chunks)
    prompt = f"""Company documents:
{context}

Employee problem: {problem}"""

    return ask_llm_structured(prompt, SYSTEM_PROMPT, Triage)


if __name__ == "__main__":
    for problem in [
        "Wi-Fi is not working for everyone on the 3rd floor",
        "I am locked out of my account and I have a client meeting in 10 minutes",
        "my laptop is running very slow",
        "I want Photoshop installed on my laptop",
        "my coffee machine is not working",
    ]:
        t = triage(problem)
        print("\n=== PROBLEM:", problem)
        print("PRIORITY   :", t.priority)
        print("NEXT ACTION:", t.next_action)
        print("REASON     :", t.reason)