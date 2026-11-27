import json
import os
from datetime import datetime

TICKETS_FILE = "tickets.json"


def create_ticket(title: str, description: str, priority: str, assigned_team: str) -> dict:
    """Create an IT support ticket.

    Args:
        title: Short title of the problem
        description: Details of the problem and the steps already suggested
        priority: One of HIGH, MEDIUM, LOW
        assigned_team: Team that should handle it, for example Network Team, Identity Team, IT Support Team
    """
    tickets = []
    if os.path.exists(TICKETS_FILE):
        with open(TICKETS_FILE, encoding="utf-8") as f:
            tickets = json.load(f)

    ticket = {
        "id": f"TKT-{len(tickets) + 1:04d}",
        "title": title,
        "description": description,
        "priority": priority,
        "assigned_team": assigned_team,
        "status": "OPEN",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    tickets.append(ticket)

    with open(TICKETS_FILE, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2)
    return ticket