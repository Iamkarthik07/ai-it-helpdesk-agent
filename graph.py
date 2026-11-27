from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from solver import generate_solution
from triage import triage
from ticket_agent import propose_ticket, validate_arguments
from tools import create_ticket


class State(TypedDict, total=False):
    problem: str
    answer: str
    sources: list
    priority: str
    next_action: str
    proposal: dict
    ticket_args: dict
    approved: bool
    ticket: dict


def solve_node(state: State):
    r = generate_solution(state["problem"])
    return {"answer": r["answer"], "sources": r["sources"]}


def triage_node(state: State):
    t = triage(state["problem"])
    return {"priority": t.priority, "next_action": t.next_action}


def propose_node(state: State):
    p = propose_ticket(state["problem"], state["answer"], state["priority"])
    return {"proposal": p}


def approval_node(state: State):
    # No side effects here: when resumed, this node runs again from the top.
    args = validate_arguments(
        state["proposal"]["arguments"],
        state["problem"],
        state["priority"],
        state["sources"],
    )
    decision = interrupt({"ticket_to_create": args})   # graph PAUSES here
    return {"approved": str(decision).strip().lower() in ("yes", "y"),
            "ticket_args": args}


def ticket_node(state: State):
    return {"ticket": create_ticket(**state["ticket_args"])}


def after_propose(state: State):
    p = state.get("proposal")
    return "approval" if p and p["name"] == "create_ticket" else END


def after_approval(state: State):
    return "create_ticket" if state.get("approved") else END


builder = StateGraph(State)
builder.add_node("solve", solve_node)
builder.add_node("triage", triage_node)
builder.add_node("propose", propose_node)
builder.add_node("approval", approval_node)
builder.add_node("create_ticket", ticket_node)

builder.add_edge(START, "solve")
builder.add_edge("solve", "triage")
builder.add_edge("triage", "propose")
builder.add_conditional_edges("propose", after_propose, {"approval": "approval", END: END})
builder.add_conditional_edges("approval", after_approval, {"create_ticket": "create_ticket", END: END})
builder.add_edge("create_ticket", END)

app = builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    problem = input("Employee problem: ")
    config = {"configurable": {"thread_id": "demo-1"}}

    result = app.invoke({"problem": problem}, config)

    print("\nSOLUTION :", result["answer"])
    print("PRIORITY :", result["priority"])
    print("NEXT     :", result["next_action"])

    if "__interrupt__" in result:
        print("\nAI wants to create this ticket:")
        for k, v in result["__interrupt__"][0].value["ticket_to_create"].items():
            print(f"  {k}: {v}")

        answer = input("\nApprove? (yes/no): ")
        result = app.invoke(Command(resume=answer), config)

    if result.get("ticket"):
        print("\nTICKET CREATED:", result["ticket"]["id"], "|", result["ticket"]["assigned_team"])
    else:
        print("\nNo ticket created.")