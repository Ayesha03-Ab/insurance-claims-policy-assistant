"""
Runs every question in eval/eval_set.csv through the real workflow and scores it.

    python eval/run_eval.py              # template answers (no LLM), writes eval/results.md and results.csv
    python eval/run_eval.py --with-llm   # also use the configured LLM (uses many API calls!)

Scores per question:
  route_ok      the router chose the expected route
  content_ok    the answer contains every expected fact and none of the forbidden text
  retrieval_ok  (policy questions) the expected policy section was retrieved
  passed        all of the above
"""
import os
import sys
from pathlib import Path

# The eval checks for exact facts in the answer, and 88 LLM calls would burn a free daily
# limit, so it runs WITHOUT the LLM unless you pass --with-llm.
if "--with-llm" not in sys.argv:
    os.environ["LLM_PROVIDER"] = "none"

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.bootstrap import ensure_ready          # noqa: E402
from src.graph import ask                       # noqa: E402
from src.llm import llm_name                    # noqa: E402
from src.rag.embeddings import get_embedder     # noqa: E402
from src.rag.reranker import get_reranker       # noqa: E402


def score(row, res):
    route = res["route"]
    ans = res["answer"].lower()
    route_ok = route == row.expected_route
    need = [x for x in row.expected_contains.split("||") if x]
    content_ok = all(x.lower() in ans for x in need)
    if row.must_not_contain:
        content_ok &= row.must_not_contain.lower() not in ans
    if row.expected_chunk:
        got = {c["chunk_id"] for r in (res["retrievals"] or []) for c in r["chunks"]}
        retrieval_ok = row.expected_chunk in got
    else:
        retrieval_ok = None
    passed = route_ok and content_ok and (retrieval_ok is not False)
    return route_ok, content_ok, retrieval_ok, passed


def main():
    ensure_ready()
    df = pd.read_csv(ROOT / "eval" / "eval_set.csv", keep_default_na=False)
    recs = []
    for row in df.itertuples():
        res = ask(row.question)
        r_ok, c_ok, k_ok, ok = score(row, res)
        recs.append(dict(id=row.id, category=row.category, question=row.question, expected_route=row.expected_route,
                         actual_route=res["route"], route_ok=r_ok, content_ok=c_ok, retrieval_ok=k_ok, passed=ok,
                         answer=res["answer"][:300].replace("\n", " | ")))
    out = pd.DataFrame(recs)
    out.to_csv(ROOT / "eval" / "results.csv", index=False)

    rag = out[out.retrieval_ok.notna()]
    by_cat = out.groupby("category").agg(questions=("passed", "size"), passed=("passed", "sum"),
                                         route_acc=("route_ok", "mean")).reset_index()
    by_cat["pass_rate"] = (by_cat.passed / by_cat.questions).round(2)
    by_cat["route_acc"] = by_cat.route_acc.round(2)

    lines = ["# Evaluation results", "",
             f"- LLM: `{llm_name()}` | embeddings: `{get_embedder().name}` | reranker: `{get_reranker().name}`",
             f"- Questions: **{len(out)}**",
             f"- Routing accuracy: **{out.route_ok.mean():.0%}**",
             f"- Answer content correct: **{out.content_ok.mean():.0%}**",
             f"- Retrieval hit (right policy section found, {len(rag)} questions): **{rag.retrieval_ok.astype(bool).mean():.0%}**",
             f"- Overall pass rate: **{out.passed.mean():.0%}** ({int(out.passed.sum())}/{len(out)})", "",
             "## By category", "", by_cat.to_markdown(index=False), ""]
    fails = out[~out.passed]
    if len(fails):
        lines += ["## Failures", "", fails[["id", "question", "expected_route", "actual_route", "route_ok",
                                           "content_ok", "retrieval_ok"]].to_markdown(index=False), ""]
    (ROOT / "eval" / "results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
