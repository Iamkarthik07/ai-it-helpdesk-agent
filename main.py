import json
import os
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langgraph.types import Command

from graph import app as agent
from tools import TICKETS_FILE

api = FastAPI(title="AI IT Helpdesk Agent")


class AnalyzeRequest(BaseModel):
    problem: str


class ApprovalRequest(BaseModel):
    thread_id: str
    approved: bool


@api.post("/analyze")
def analyze(req: AnalyzeRequest):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"problem": req.problem}, config)

    response = {
        "thread_id": thread_id,
        "solution": result["answer"],
        "sources": result["sources"],
        "priority": result["priority"],
        "next_action": result["next_action"],
    }
    if "__interrupt__" in result:
        response["status"] = "waiting_for_approval"
        response["proposed_ticket"] = result["__interrupt__"][0].value["ticket_to_create"]
    else:
        response["status"] = "no_ticket_proposed"
    return response


@api.post("/approve")
def approve(req: ApprovalRequest):
    config = {"configurable": {"thread_id": req.thread_id}}

    if not agent.get_state(config).next:
        raise HTTPException(status_code=404, detail="No pending approval for this thread_id")

    result = agent.invoke(Command(resume="yes" if req.approved else "no"), config)

    if result.get("ticket"):
        return {"status": "ticket_created", "ticket": result["ticket"]}
    return {"status": "rejected", "ticket": None}


@api.get("/tickets")
def list_tickets():
    if not os.path.exists(TICKETS_FILE):
        return []
    with open(TICKETS_FILE, encoding="utf-8") as f:
        return json.load(f)