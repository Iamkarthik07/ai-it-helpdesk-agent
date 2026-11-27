from rag import retrieve
from solver import generate_solution

for q in ["pc hanging a lot since morning",
          "how do I reset my email password and also fix my printer"]:
    print("\n>>", q)
    for r in retrieve(q, k=3):
        print("  ", r["source"], round(r["distance"], 3))
    print("ANSWER:", generate_solution(q)["answer"])