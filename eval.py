"""Evaluation harness: score the RAG system against the golden dataset.

Metrics:
  - retrieval hit rate   (expected filing appears in top-k chunks)
  - citation accuracy    (answer cites the expected filing)
  - keyword coverage     (answer contains expected concepts - proxy for faithfulness)
  - abstention rate      (refuses unanswerable questions correctly)
"""
import json
import re
import time
from pathlib import Path

from query import answer

GOLDEN_PATH = Path("eval/golden_set.json")
REPORT_PATH = Path("eval/eval_report.json")
ABSTAIN_PHRASE = "do not contain enough information"


def run() -> dict:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    results = []

    for c in cases:
        t0 = time.time()
        text, retrieved = answer(c["question"])
        elapsed = time.time() - t0

        cited = set(re.findall(r"\[source:\s*([A-Z]+)_10k", text))
        row = {
            "id": c["id"],
            "question": c["question"],
            "type": c["type"],
            "seconds": round(elapsed, 1),
        }

        if c["type"] == "answerable":
            row["retrieval_hit"] = any(m["source"] == c["expected_source"] for _, m, _ in retrieved)
            row["citation_ok"] = c["expected_source"].split("_")[0] in cited
            row["keywords_ok"] = any(k.lower() in text.lower() for k in c["must_contain_any"])
        else:
            refused = ABSTAIN_PHRASE in text.lower()
            row["abstained"] = refused

        results.append(row)
        print(f"[{c['id']:>2}/14] {c['type']:<12} {elapsed:>5.1f}s  {c['question'][:60]}", flush=True)

    ans = [r for r in results if r["type"] == "answerable"]
    unans = [r for r in results if r["type"] == "unanswerable"]
    summary = {
        "retrieval_hit_rate": sum(r["retrieval_hit"] for r in ans) / len(ans),
        "citation_accuracy": sum(r["citation_ok"] for r in ans) / len(ans),
        "keyword_coverage": sum(r["keywords_ok"] for r in ans) / len(ans),
        "abstention_rate": sum(r.get("abstained", False) for r in unans) / len(unans),
    }

    print("\n===== EVAL REPORT =====")
    for k, v in summary.items():
        print(f"  {k:<20} {v:.0%}")
    REPORT_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"\nFull report saved to {REPORT_PATH}")
    return summary


if __name__ == "__main__":
    run()