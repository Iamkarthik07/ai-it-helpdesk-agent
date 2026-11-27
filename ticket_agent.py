import ollama

from tools import create_ticket
from solver import generate_solution
from triage import triage

DEFAULT_TEAM = "IT Support Team"

TEAM_BY_SOURCE = {
    "wifi_troubleshooting.md": "Network Team",
    "login_issues.md": "Identity Team",
}

SYSTEM_PROMPT = """You are an IT helpdesk assistant.
Use the create_ticket tool to raise a support ticket for the employee's problem.
Use the given priority. Choose the team from this list:
Network Team, Identity Team, IT Support Team."""


def propose_ticket(problem: str, solution: str, priority: str) -> dict | None:
    """Ask the LLM to PROPOSE a tool call. We do NOT run it here."""
    prompt = f"""Employee problem: {problem}
Suggested solution: {solution}
Priority: {priority}

Raise a ticket."""

    response = ollama.chat(
        model="llama3.2",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        tools=[create_ticket],
        options={"temperature": 0},
    )

    calls = response.message.tool_calls or []
    if not calls:
        return None
    call = calls[0]
    return {"name": call.function.name, "arguments": dict(call.function.arguments)}


def pick_team(sources: list[str]) -> str:
    for s in sources:
        if s in TEAM_BY_SOURCE:
            return TEAM_BY_SOURCE[s]
    return DEFAULT_TEAM


def validate_arguments(args: dict, problem: str, priority: str, sources: list[str]) -> dict:
    """LLM output is untrusted. Fix or fill arguments before we run anything."""
    description = str(args.get("description", problem)).replace("\\n", "\n")
    description = description.replace("\\u201c", '"').replace("\\u201d", '"')

    return {
        "title": str(args.get("title") or problem)[:100],
        "description": description,
        "priority": priority,                 # from triage, not the LLM
        "assigned_team": pick_team(sources),  # from retrieval, not the LLM
    }


if __name__ == "__main__":
    problem = "Wi-Fi is not working for everyone on the 3rd floor"
    sol = generate_solution(problem)
    t = triage(problem)

    proposal = propose_ticket(problem, sol["answer"], t.priority)
    print("LLM PROPOSED:", proposal)

    if proposal and proposal["name"] == "create_ticket":
        safe_args = validate_arguments(proposal["arguments"], problem, t.priority, sol["sources"])
        print("VALIDATED   :", safe_args)
        ticket = create_ticket(**safe_args)   # OUR code runs it
        print("TICKET CREATED:", ticket)