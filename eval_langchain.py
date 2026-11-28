import re

from eval import TEST_CASES, mark
from solver import MAX_DISTANCE
from rag_langchain import retrieve, answer


def check_retrieval(case):
    chunks = [d for d, s in retrieve(case["query"]) if s < MAX_DISTANCE]
    found = {d.metadata["source"] for d in chunks}
    if case["source"] is None:
        return len(found) == 0, f"got {sorted(found)}"
    return case["source"] in found, f"got {sorted(found)}"


def check_answer(case):
    text = answer(case["query"])["answer"]
    problems = []
    for p in case["must_have"]:
        if not re.search(p, text, re.IGNORECASE):
            problems.append(f"missing '{p}'")
    for p in case["must_not"]:
        if re.search(p, text, re.IGNORECASE):
            problems.append(f"contains forbidden '{p}'")
    return len(problems) == 0, "; ".join(problems)


if __name__ == "__main__":
    totals = {"retrieval": [0, 0], "answer": [0, 0]}
    for case in TEST_CASES:
        print("\n>>", case["query"])
        for name, fn in [("retrieval", check_retrieval), ("answer", check_answer)]:
            ok, detail = fn(case)
            print(f"   {name:<9}: {mark(ok)}  {detail if ok is not True else ''}")
            totals[name][1] += 1
            totals[name][0] += int(ok)

    print("\n===== SUMMARY (LangChain pipeline) =====")
    for name, (passed, total) in totals.items():
        print(f"{name:<10}: {passed}/{total}  ({100 * passed // max(total, 1)}%)")