import re

from solver import generate_solution, MAX_DISTANCE
from rag import retrieve
from triage import triage

# source = doc that SHOULD be retrieved (None = out of scope, nothing should match)
# priority = expected priority (None = we don't check)
# must_have = regex patterns that must appear in the answer
# must_not = regex patterns that must NOT appear (known hallucinations)
TEST_CASES = [
    {"query": "Wi-Fi is not working for everyone on the 3rd floor",
     "source": "wifi_troubleshooting.md", "priority": "HIGH",
     "must_have": [r"CorpNet"], "must_not": []},
    {"query": "my laptop cannot connect to the network",
     "source": "wifi_troubleshooting.md", "priority": None,
     "must_have": [r"CorpNet"], "must_not": []},
    {"query": "wifi is connected but there is no internet",
     "source": "wifi_troubleshooting.md", "priority": None,
     "must_have": [r"ipconfig"], "must_not": []},
    {"query": "I am locked out of my account and I have a client meeting in 10 minutes",
     "source": "login_issues.md", "priority": "HIGH",
     "must_have": [r"30 minutes"], "must_not": [r"(?<!\d)5 minutes"]},
    {"query": "I forgot my password",
     "source": "login_issues.md", "priority": None,
     "must_have": [r"Self Service"], "must_not": []},
    {"query": "my laptop is running very slow",
     "source": "slow_system.md", "priority": "MEDIUM",
     "must_have": [r"Task Manager"], "must_not": []},
    {"query": "I want Photoshop installed on my laptop",
     "source": "software_installation.md", "priority": "LOW",
     "must_have": [r"Software Center"], "must_not": []},
    {"query": "my coffee machine is not working",
     "source": None, "priority": None,
     "must_have": [r"could not find"], "must_not": []},
    {"query": "what is the weather today",
     "source": None, "priority": None,
     "must_have": [r"could not find"], "must_not": []},
    # ---- harder, messier queries ----
    {"query": "net not working",
     "source": "wifi_troubleshooting.md", "priority": None,
     "must_have": [r"Wi-Fi|CorpNet|ipconfig"], "must_not": []},
    {"query": "cant login pls help urgent",
     "source": "login_issues.md", "priority": None,
     "must_have": [r"Caps Lock|Self Service|Identity"], "must_not": []},
    {"query": "pc hanging a lot since morning",
     "source": "slow_system.md", "priority": None,
     "must_have": [r"Task Manager|restart"], "must_not": []},
    {"query": "can I install Zoom myself?",
     "source": "software_installation.md", "priority": None,
     "must_have": [r"Software Center|ticket"], "must_not": []},
    # multi-issue query: safe "not found" is OK, invented printer guide is NOT
    {"query": "how do I reset my email password and also fix my printer",
     "source": "login_issues.md", "priority": None,
     "must_have": [], "must_not": [r"Printer Troubleshooting", r"Restart the printer"]},
]


def check_retrieval(case):
    chunks = [c for c in retrieve(case["query"], k=2) if c["distance"] < MAX_DISTANCE]
    found = {c["source"] for c in chunks}
    if case["source"] is None:
        return len(found) == 0, f"got {sorted(found)}"
    return case["source"] in found, f"got {sorted(found)}"


def check_priority(case):
    if case["priority"] is None:
        return None, ""
    got = triage(case["query"]).priority
    return got == case["priority"], f"expected {case['priority']}, got {got}"


def check_answer(case):
    answer = generate_solution(case["query"])["answer"]
    problems = []
    for p in case["must_have"]:
        if not re.search(p, answer, re.IGNORECASE):
            problems.append(f"missing '{p}'")
    for p in case["must_not"]:
        if re.search(p, answer, re.IGNORECASE):
            problems.append(f"contains forbidden '{p}'")
    return len(problems) == 0, "; ".join(problems)


def mark(ok):
    return "SKIP" if ok is None else ("PASS" if ok else "FAIL")


if __name__ == "__main__":
    totals = {"retrieval": [0, 0], "priority": [0, 0], "answer": [0, 0]}

    for case in TEST_CASES:
        print("\n>>", case["query"])
        for name, fn in [("retrieval", check_retrieval),
                         ("priority", check_priority),
                         ("answer", check_answer)]:
            ok, detail = fn(case)
            print(f"   {name:<9}: {mark(ok)}  {detail if ok is not True else ''}")
            if ok is not None:
                totals[name][1] += 1
                totals[name][0] += int(ok)

    print("\n===== SUMMARY =====")
    for name, (passed, total) in totals.items():
        print(f"{name:<10}: {passed}/{total}  ({100 * passed // max(total, 1)}%)")