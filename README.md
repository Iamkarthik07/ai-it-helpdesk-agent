# AI-Powered IT Helpdesk Agent

An AI agent that helps employees with IT problems. It searches company
documents (RAG), suggests a solution, sets the priority, and creates a
support ticket only after human approval.

## Flow
Employee problem -> RAG retrieval -> Solution -> Priority + next action
-> Proposed ticket (tool call) -> Human approval -> Ticket created

## Tech
Python, Ollama (llama3.2, nomic-embed-text), ChromaDB, LangGraph,
FastAPI, Pydantic

## Key design decisions
- **Grounded answers:** the LLM answers only from retrieved documents.
- **Distance threshold:** out-of-scope questions never reach the LLM.
- **Structured output:** priority and next action are validated with a Pydantic schema.
- **Untrusted tool calls:** LLM tool arguments are validated; priority and
  team come from my own pipeline (triage + retrieval source), not from the LLM.
- **Human-in-the-loop:** LangGraph `interrupt` pauses before ticket creation.

## Run
1. Install Ollama, then: `ollama pull llama3.2` and `ollama pull nomic-embed-text`
2. `pip install -r requirements.txt`
3. `python rag.py` (builds the vector index from /docs)
4. `uvicorn main:api --reload`, then open http://127.0.0.1:8000/docs
   - POST /analyze, then POST /approve with the returned thread_id
5. `python eval.py` (run evaluation)

## Evaluation
14 labeled test cases checking retrieval, priority and answer quality.
Result: retrieval 14/14, priority 4/4, answer 14/14.

Issues the evaluation helped me find and fix:
- The LLM mixed up "5 attempts" and "30 minutes" from the docs.
- Informal wording ("pc hanging") missed retrieval; fixed by adding synonyms to the docs.
- A prompt change for multi-issue queries made the model invent a
  non-existent document, so I reverted it and added a "must not contain" check.

## Limitations
- The test set is small and written by me; I tuned the system on it, so
  results are optimistic. A held-out set is needed.
- Answer checks are keyword-based (LLM-as-judge would be better).
- Multi-issue queries are rejected safely instead of answered partially.
- In-memory checkpointer: pending approvals are lost on server restart
  (use SQLite/Postgres in production).
- Tickets are stored in a JSON file instead of ServiceNow/Jira.